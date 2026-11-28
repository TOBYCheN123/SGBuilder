package IncrementalExpander;

import org.janusgraph.core.*;
import org.janusgraph.core.schema.JanusGraphManagement;
import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversalSource;
import org.apache.tinkerpop.gremlin.structure.Edge;
import org.apache.tinkerpop.gremlin.structure.Vertex;
import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.__;

import java.io.*;
import java.util.*;
import java.util.stream.Collectors;
// 引入 Jackson 用于生成 JSON (如果项目中已有其他 JSON 库如 Gson 也可替换)
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

public class GraphBasedPhishingDetector {

    // --- 配置常量 ---
    private static final int DYNAMIC_THRESHOLD = 10;
    private static final int MIN_GROUP_SIZE = 2;
    private static final String ML_PYTHON_SCRIPT = "ml_model.py";
    private static final double SMALL_AMOUNT_THRESHOLD = 0.01;
    private static final long CONTRACT_CALL_BLOCK_BIN_SIZE = 500;

    private final JanusGraph graph;
    private final GraphTraversalSource g;
    private final ObjectMapper objectMapper; // 用于生成 JSON

    public GraphBasedPhishingDetector(JanusGraph graph) {
        this.graph = graph;
        this.g = graph.traversal();
        this.objectMapper = new ObjectMapper();
    }

    /**
     * 确保图库中存在必要的属性和索引
     */
    public void ensureSchema() {
        JanusGraphManagement m = graph.openManagement();
        try {
            if (m.getPropertyKey("gang") == null) {
                m.makePropertyKey("gang").dataType(String.class).make();
            }
            if (m.getGraphIndex("gang_index") == null) {
                m.buildIndex("gang_index", Vertex.class)
                    .addKey(m.getPropertyKey("gang"))
                    .buildCompositeIndex();
            }
            m.commit();
            System.out.println("Ensured properties and indexes exist.");
        } catch (Exception e) {
            System.out.println("Error ensuring schema: " + e.getMessage());
            e.printStackTrace();
            m.rollback();
        }
    }

    /**
     * 主要的探索和检测方法
     * @param seedAddress 初始种子地址 (已去除 0x 且小写)
     * @return 发现的所有团伙成员地址集合
     */
    public Set<String> exploreAndDetect(String seedAddress) {
        System.out.println("Starting exploration from seed address: " + seedAddress);

        Set<String> processedNodes = new HashSet<>();
        // 使用 LinkedHashSet 保持插入顺序，或者直接用 HashSet
        Set<String> gangMembers = new HashSet<>(Collections.singletonList(seedAddress));
        Set<String> checkedNeighbors = new HashSet<>();
        Deque<String> workingQueue = new ArrayDeque<>();
        workingQueue.add(seedAddress);

        FunderCreatorHeuristic funderCreatorHeuristic = new FunderCreatorHeuristic(this);
        SG1Heuristic sg1Heuristic = new SG1Heuristic(this);
        SG2Heuristic sg2Heuristic = new SG2Heuristic(this);

        while (!workingQueue.isEmpty()) {
            String currentNode = workingQueue.poll();
            if (processedNodes.contains(currentNode)) {
                continue;
            }

            System.out.println("Processing node: " + currentNode);
            try {
                Vertex currentVertex = findVertexByNodeId(currentNode);
                if (currentVertex == null) {
                    System.out.println("Node not found in graph: " + currentNode);
                    processedNodes.add(currentNode);
                    continue;
                }

                List<Edge> allTxs = getEdgesForNode(currentVertex, g);
                List<Edge> relevantTxs = preprocessTxEdges(allTxs);

                processedNodes.add(currentNode);
                gangMembers.add(currentNode);

                // 应用启发式规则
                Set<String> fcNewMembers = funderCreatorHeuristic.apply(currentVertex, allTxs, processedNodes, gangMembers, checkedNeighbors, g, seedAddress);
                workingQueue.addAll(fcNewMembers);

                Set<String> sg1NewMembers = sg1Heuristic.apply(currentVertex, relevantTxs, gangMembers, checkedNeighbors, g, seedAddress);
                workingQueue.addAll(sg1NewMembers);

                Set<String> sg2NewMembers = sg2Heuristic.apply(currentVertex, relevantTxs, gangMembers, checkedNeighbors, g, seedAddress);
                workingQueue.addAll(sg2NewMembers);

            } catch (Exception e) {
                System.out.println("Error during processing of node " + currentNode + ": " + e.getMessage());
                e.printStackTrace();
            }
        }

        // 最终确认种子节点也为团伙成员并写入
        updateNodeAsGangMember(seedAddress, seedAddress, g);
        System.out.println("Exploration completed for seed " + seedAddress + ". Final gang size: " + gangMembers.size());
        
        return gangMembers;
    }

    // --- 辅助方法 (保持不变) ---

    public Vertex findVertexByNodeId(String nodeId) {
        try {
            return g.V().has("bulkLoader.vertex.id", nodeId).tryNext().orElse(null);
        } catch (Exception e) {
            return null;
        }
    }

    public List<Edge> getEdgesForNode(Vertex node, GraphTraversalSource g) {
        return g.V(node).bothE().toList();
    }

    public List<Edge> preprocessTxEdges(List<Edge> edges) {
        return edges.stream()
                .filter(edge -> {
                    String valueStr = "0";
                    String typeStr = "";
                    try {
                        Object valueObj = edge.property("value").value();
                        valueStr = valueObj != null ? valueObj.toString() : "0";
                    } catch (IllegalStateException e) { }
                    try {
                        Object typeObj = edge.property("type").value();
                        typeStr = typeObj != null ? typeObj.toString() : "";
                    } catch (IllegalStateException e) { }
                    return !"0".equals(valueStr) && !"CREATE".equalsIgnoreCase(typeStr);
                })
                .collect(Collectors.toList());
    }

    /**
     * 从图库中查询并提取账户特征
     * @param address 账户地址 (已处理，无 0x 前缀)
     * @param g GraphTraversalSource
     * @return 特征 Map，如果失败返回 null
     */
    public Map<String, Object> extractAccountFeaturesFromGraph(String address, GraphTraversalSource g) {

        List<Map<String, Object>> txList = new ArrayList<>();
        try {
            // 获取所有入边 (交易目标是 address)
            List<Map<String, Object>> inTxs = g.V().has("bulkLoader.vertex.id", address)
                    .inE() // 使用 schema.txt 中定义的边标签
                    .project("source", "target", "value", "block_number", "gas", "input", "type", "source_address") // 投影所需属性
                        .by(__.outV().values("bulkLoader.vertex.id")) // source
                        .by(__.inV().values("bulkLoader.vertex.id"))  // target (就是 address)
                        .by(__.values("value")) // value (根据 schema.txt, 属性名是 "value"，JanusGraph内部存储为 all_value)
                        .by(__.values("block_number")) // block_number
                        .by(__.values("gas")) // gas
                        .by(__.values("input")) // input
                        .by(__.values("type")) // type
                        .by(__.values("source_address")) // source_address
                    .toList();

            // 获取所有出边 (交易源是 address)
            List<Map<String, Object>> outTxs = g.V().has("bulkLoader.vertex.id", address)
                    .outE() // 使用 schema.txt 中定义的边标签
                    .project("source", "target", "value", "block_number", "gas", "input", "type", "source_address") // 投影所需属性
                        .by(__.outV().values("bulkLoader.vertex.id"))  // source (就是 address)
                        .by(__.inV().values("bulkLoader.vertex.id")) // target
                        .by(__.values("value")) // value (根据 schema.txt, 属性名是 "value")
                        .by(__.values("block_number")) // block_number
                        .by(__.values("gas")) // gas
                        .by(__.values("input")) // input
                        .by(__.values("type")) // type
                        .by(__.values("source_address")) // source_address
                    .toList();

            txList.addAll(inTxs);
            txList.addAll(outTxs);
        } catch (Exception e) {
            System.out.println("❌ Failed to fetch transactions for address " + address + ": " + e.getMessage());
            e.printStackTrace();
            return null;
        }

        if (txList.isEmpty()) {
            System.out.println("No transactions found for address: " + address);
            return null;
        }

        // ========================
        // 📊 基础交易行为特征
        // ========================
        Map<String, Object> features = new HashMap<>();
        List<Map<String, Object>> inTxs = txList.stream().filter(tx -> address.equals(tx.get("target"))).collect(Collectors.toList());
        List<Map<String, Object>> outTxs = txList.stream().filter(tx -> address.equals(tx.get("source"))).collect(Collectors.toList());

        features.put("in_degree", (long) inTxs.size());
        features.put("out_degree", (long) outTxs.size());
        features.put("total_tx_count", (long) txList.size());
        features.put("unique_in_counterparties", (long) inTxs.stream().map(tx -> tx.get("source")).distinct().count());
        features.put("unique_out_counterparties", (long) outTxs.stream().map(tx -> tx.get("target")).distinct().count());

        // 处理金额
        List<Double> inAmounts = inTxs.stream().map(tx -> {
            Object val = tx.get("value");
            try {
                return val != null ? Double.parseDouble(val.toString()) : 0.0;
            } catch (NumberFormatException e) {
                return 0.0;
            }
        }).collect(Collectors.toList());
        List<Double> outAmounts = outTxs.stream().map(tx -> {
            Object val = tx.get("value");
            try {
                return val != null ? Double.parseDouble(val.toString()) : 0.0;
            } catch (NumberFormatException e) {
                return 0.0;
            }
        }).collect(Collectors.toList());

        features.put("avg_in_amount", inAmounts.isEmpty() ? 0.0 : inAmounts.stream().mapToDouble(d -> d).average().orElse(0.0));
        features.put("avg_out_amount", outAmounts.isEmpty() ? 0.0 : outAmounts.stream().mapToDouble(d -> d).average().orElse(0.0));
        features.put("std_in_amount", inAmounts.size() <= 1 ? 0.0 : calculateStd(inAmounts));
        features.put("std_out_amount", outAmounts.size() <= 1 ? 0.0 : calculateStd(outAmounts));
        features.put("max_in_amount", inAmounts.isEmpty() ? 0.0 : Collections.max(inAmounts));
        features.put("max_out_amount", outAmounts.isEmpty() ? 0.0 : Collections.max(outAmounts));
        features.put("min_in_amount", inAmounts.isEmpty() ? 0.0 : Collections.min(inAmounts));
        features.put("min_out_amount", outAmounts.isEmpty() ? 0.0 : Collections.min(outAmounts));
        features.put("total_in_value", inAmounts.isEmpty() ? 0.0 : inAmounts.stream().mapToDouble(d -> d).sum());
        features.put("total_out_value", outAmounts.isEmpty() ? 0.0 : outAmounts.stream().mapToDouble(d -> d).sum());

        // 处理 ERC20
        long inErc20Count = inTxs.stream().filter(tx -> "erc20".equals(tx.get("type"))).count();
        long outErc20Count = outTxs.stream().filter(tx -> "erc20".equals(tx.get("type"))).count();

        // 安全的类型转换和空值检查
        Object inDegreeObj = features.get("in_degree");
        Object outDegreeObj = features.get("out_degree");

        long inDegreeValue = (inDegreeObj instanceof Number) ? ((Number) inDegreeObj).longValue() : 0L;
        long outDegreeValue = (outDegreeObj instanceof Number) ? ((Number) outDegreeObj).longValue() : 0L;

        features.put("in_erc20_ratio", inDegreeValue == 0L ? 0.0 : (double) inErc20Count / (double) inDegreeValue);
        features.put("out_erc20_ratio", outDegreeValue == 0L ? 0.0 : (double) outErc20Count / (double) outDegreeValue);

        features.put("has_self_tx", txList.stream().anyMatch(tx -> address.equals(tx.get("source")) && address.equals(tx.get("target"))) ? 1L : 0L);
            
        // 处理区块
        List<Long> blockNumbers = txList.stream().map(tx -> {
            Object blk = tx.get("block_number");
            try {
                return blk != null ? Long.parseLong(blk.toString()) : 0L;
            } catch (NumberFormatException e) {
                return 0L;
            }
        }).sorted().collect(Collectors.toList());
        if (!blockNumbers.isEmpty()) {
            long minBlock = blockNumbers.get(0);
            long maxBlock = blockNumbers.get(blockNumbers.size() - 1);
            
            // 安全的类型转换
            Object blockSpanValue = maxBlock - minBlock + 1;
            Object totalTxCountValue = features.get("total_tx_count");
            
            long blockSpan = (Long) blockSpanValue;
            long totalTxCount = (totalTxCountValue instanceof Number) ? ((Number) totalTxCountValue).longValue() : 0L;
            
            features.put("block_span", blockSpan);
            features.put("tx_per_block", blockSpan == 0L ? 0.0 : (double) totalTxCount / (double) blockSpan);

            if (blockSpan > 1) { // 避免除零
                Map<Long, Long> blockBuckets = new HashMap<>();
                for (long block : blockNumbers) {
                    long bucket = ((block - minBlock) / CONTRACT_CALL_BLOCK_BIN_SIZE) * CONTRACT_CALL_BLOCK_BIN_SIZE + minBlock;
                    blockBuckets.merge(bucket, 1L, Long::sum);
                }
                long totalTxs = blockNumbers.size();
                double entropy = 0.0;
                for (long count : blockBuckets.values()) {
                    double prob = (double) count / totalTxs;
                    if (prob > 0) { // 避免 log(0)
                        entropy -= prob * Math.log(prob);
                    }
                }
                features.put("block_dist_entropy", entropy);
            } else {
                features.put("block_dist_entropy", 0.0);
            }
        } else {
            features.put("block_span", 0L);
            features.put("tx_per_block", 0.0);
            features.put("block_dist_entropy", 0.0);
        }

        // 处理输入 (input)
        long emptyInputCount = txList.stream().filter(tx -> "0x".equals(tx.get("input"))).count();
        features.put("has_empty_input", emptyInputCount > 0 ? 1L : 0L);
        features.put("has_complex_input", (txList.size() - emptyInputCount) > 0 ? 1L : 0L);

        // 处理 Gas
        List<Long> gasValues = txList.stream().map(tx -> {
            Object gas = tx.get("gas");
            if (gas == null) { // <--- 首先检查对象是否为 null
                return 0L; // 如果 gas 为 null，返回默认值 0
            }
            if (gas instanceof String && ((String) gas).startsWith("0x")) {
                try {
                    return Long.parseLong(((String) gas).substring(2), 16);
                } catch (NumberFormatException e) {
                    return 0L;
                }
            } else {
                try {
                    return Long.parseLong(gas.toString());
                } catch (NumberFormatException e) {
                    return 0L;
                }
            }
        }).collect(Collectors.toList());

        features.put("avg_gas_used", gasValues.isEmpty() ? 0.0 : gasValues.stream().mapToLong(l -> l).average().orElse(0.0));
        features.put("max_gas_used", gasValues.isEmpty() ? 0L : Collections.max(gasValues));
        features.put("min_gas_used", gasValues.isEmpty() ? 0L : Collections.min(gasValues));
        features.put("median_gas_used", gasValues.isEmpty() ? 0.0 : calculateMedian(gasValues));
        features.put("gas_std", gasValues.size() <= 1 ? 0.0 : calculateStdLong(gasValues));

        // ========================
        // 🤖 合约调用特征
        // ========================
        List<Map<String, Object>> contractCalls = txList.stream().filter(tx -> !("0x".equals(tx.get("input")))).collect(Collectors.toList());
        List<Map<String, Object>> normalCalls = txList.stream().filter(tx -> "0x".equals(tx.get("input"))).collect(Collectors.toList());

        features.put("num_contract_calls", (long) contractCalls.size());
        
        // 安全的类型转换
        Object totalTxCountObj = features.get("total_tx_count");
        long totalTxCountForRatio = (totalTxCountObj instanceof Number) ? ((Number) totalTxCountObj).longValue() : 1L;
        features.put("contract_call_ratio", totalTxCountForRatio == 0L ? 0.0 : (double) contractCalls.size() / (double) totalTxCountForRatio);
        
        features.put("unique_targets_in_contract_calls", (long) contractCalls.stream().map(tx -> tx.get("target")).distinct().count());
        features.put("unique_sources_in_contract_calls", (long) contractCalls.stream().map(tx -> tx.get("source")).distinct().count());
        
        features.put("avg_gas_contract_call", contractCalls.isEmpty() ? 0.0 : contractCalls.stream().mapToLong(tx -> {
            Object gas = tx.get("gas");
            if (gas == null) { // <--- 首先检查对象是否为 null
                return 0L; // 如果 gas 为 null，返回默认值 0
            }
            if (gas instanceof String && ((String) gas).startsWith("0x")) {
                try {
                    return Long.parseLong(((String) gas).substring(2), 16);
                } catch (NumberFormatException e) {
                    return 0L;
                }
            } else {
                try {
                    return Long.parseLong(gas.toString());
                } catch (NumberFormatException e) {
                    return 0L;
                }
            }
        }).average().orElse(0.0));
        
        features.put("avg_gas_normal_tx", normalCalls.isEmpty() ? 0.0 : normalCalls.stream().mapToLong(tx -> {
            Object gas = tx.get("gas");
            if (gas == null) { // <--- 首先检查对象是否为 null
                return 0L; // 如果 gas 为 null，返回默认值 0
            }
            if (gas instanceof String && ((String) gas).startsWith("0x")) {
                try {
                    return Long.parseLong(((String) gas).substring(2), 16);
                } catch (NumberFormatException e) {
                    return 0L;
                }
            } else {
                try {
                    return Long.parseLong(gas.toString());
                } catch (NumberFormatException e) {
                    return 0L;
                }
            }
        }).average().orElse(0.0));
        
        // 安全的类型转换
        Object avgGasContractCallObj = features.get("avg_gas_contract_call");
        Object avgGasNormalTxObj = features.get("avg_gas_normal_tx");
        
        double avgGasContractCall = (avgGasContractCallObj instanceof Number) ? ((Number) avgGasContractCallObj).doubleValue() : 0.0;
        double avgGasNormalTx = (avgGasNormalTxObj instanceof Number) ? ((Number) avgGasNormalTxObj).doubleValue() : 0.0;
        
        features.put("gas_ratio_contract_vs_normal", avgGasNormalTx == 0.0 ? 0.0 : avgGasContractCall / avgGasNormalTx);

        if (!contractCalls.isEmpty()) {
            Map<String, Long> targetCounts = contractCalls.stream()
                    .collect(Collectors.groupingBy(tx -> tx.get("target").toString(), Collectors.counting()));
            features.put("max_repeated_target_in_contract_calls", Collections.max(targetCounts.values()));
            features.put("num_targets_called_more_than_once", (long) targetCounts.values().stream().filter(count -> count > 1).count());
        } else {
            features.put("max_repeated_target_in_contract_calls", 0L);
            features.put("num_targets_called_more_than_once", 0L);
        }

        List<Map<String, Object>> receivedContractCalls = inTxs.stream().filter(tx -> !("0".equals(tx.get("input")))).collect(Collectors.toList());
        features.put("received_contract_calls", (long) receivedContractCalls.size());
        features.put("received_from_unique_contracts", (long) receivedContractCalls.stream().map(tx -> tx.get("source")).distinct().count());

        List<Map<String, Object>> smallContractCalls = contractCalls.stream().filter(tx -> {
            Object val = tx.get("value");
            try {
                return val != null && Double.parseDouble(val.toString()) < SMALL_AMOUNT_THRESHOLD;
            } catch (NumberFormatException e) {
                return false;
            }
        }).collect(Collectors.toList());
        features.put("num_small_amount_contract_calls", (long) smallContractCalls.size());

        if (contractCalls.size() >= 2) {
            List<Long> sortedContractCallBlocks = contractCalls.stream().map(tx -> {
                Object blk = tx.get("block_number");
                try {
                    return blk != null ? Long.parseLong(blk.toString()) : 0L;
                } catch (NumberFormatException e) {
                    return 0L;
                }
            }).sorted().collect(Collectors.toList());
            List<Long> blockDiffs = new ArrayList<>();
            for (int i = 1; i < sortedContractCallBlocks.size(); i++) {
                blockDiffs.add(sortedContractCallBlocks.get(i) - sortedContractCallBlocks.get(i - 1));
            }
            features.put("min_blocks_between_contract_calls", blockDiffs.isEmpty() ? -1L : Collections.min(blockDiffs));
            features.put("avg_blocks_between_contract_calls", blockDiffs.isEmpty() ? -1.0 : blockDiffs.stream().mapToLong(l -> l).average().orElse(-1.0));
        } else {
            features.put("min_blocks_between_contract_calls", -1L);
            features.put("avg_blocks_between_contract_calls", -1.0);
        }

        // ========================
        // 💰 Token特征
        // ========================
        // 注意：Schema.txt 中没有 token_symbol 等列，如果图中没有这些属性，这些特征将为 0
        features.put("unique_token_in", (long) inTxs.stream().filter(tx -> tx.containsKey("source_address") && tx.get("source_address") != null).map(tx -> tx.get("source_address")).distinct().count());
        features.put("unique_token_out", (long) outTxs.stream().filter(tx -> tx.containsKey("source_address") && tx.get("source_address") != null).map(tx -> tx.get("source_address")).distinct().count());

        // 添加地址和标签
        features.put("address", address);
        features.put("category", "Unknown");

        return features;
    }

    // 辅助方法：计算标准差
    private double calculateStd(List<Double> values) {
        if (values.size() <= 1) return 0.0;
        double mean = values.stream().mapToDouble(d -> d).average().orElse(0.0);
        double sumSquares = values.stream().mapToDouble(d -> Math.pow(d - mean, 2)).sum();
        return Math.sqrt(sumSquares / (values.size() - 1));
    }

    // 辅助方法：计算标准差 (Long)
    private double calculateStdLong(List<Long> values) {
        if (values.size() <= 1) return 0.0;
        double mean = values.stream().mapToLong(l -> l).average().orElse(0.0);
        double sumSquares = values.stream().mapToDouble(l -> Math.pow(l - mean, 2)).sum();
        return Math.sqrt(sumSquares / (values.size() - 1));
    }

    // 辅助方法：计算中位数
    private double calculateMedian(List<Long> values) {
        if (values.isEmpty()) return 0.0;
        List<Long> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        int size = sorted.size();
        if (size % 2 == 0) {
            return (sorted.get(size / 2 - 1) + sorted.get(size / 2)) / 2.0;
        } else {
            return sorted.get(size / 2);
        }
    }


    /**
     * 执行外部 Python 脚本获取 ML 模型预测结果
     * 此方法现在接收特征 Map，将其序列化为 JSON 并通过标准输入传递给 Python 脚本。
     * @param features 特征 Map
     * @return ML 模型的预测结果（例如 "true,0.85"）
     */
    public String runMLModel(Map<String, Object> features) {
        if (features == null) {
             System.out.println("Features map is null, cannot run ML model.");
             return null;
        }
        ProcessBuilder processBuilder = new ProcessBuilder("bash", "-c", "source activate py311 && python " + ML_PYTHON_SCRIPT);

        StringBuilder output = new StringBuilder();
        StringBuilder error = new StringBuilder();

        try {
            Process process = processBuilder.start();

            // 将特征 Map 序列化为 JSON 并写入标准输入
            try (OutputStreamWriter writer = new OutputStreamWriter(process.getOutputStream())) {
                String jsonFeatures = new com.fasterxml.jackson.databind.ObjectMapper().writeValueAsString(features);
                writer.write(jsonFeatures);
                writer.flush(); // 确保数据被发送
            } catch (IOException e) {
                System.out.println("Failed to serialize features to JSON or write to process input: " + e.getMessage());
                e.printStackTrace();
                return null;
            }

            // 读取标准输出
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    output.append(line).append("\n");
                }
            }

            // 读取标准错误（可选，用于调试）
            try (BufferedReader reader = new BufferedReader(new InputStreamReader(process.getErrorStream()))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    error.append(line).append("\n");
                }
            }

            int exitCode = process.waitFor();
            if (exitCode != 0) {
                System.out.println("ML Python script exited with code " + exitCode + ": " + error.toString()); // 修复：使用 + 拼接字符串
                return null;
            }

            String result = output.toString().trim();
            System.out.println("ML script output: " + result);
            return result;

        } catch (IOException | InterruptedException e) {
            System.out.println("Failed to execute ML Python script: " + e.getMessage());
            e.printStackTrace();
            Thread.currentThread().interrupt(); // Restore interrupted state
            return null;
        }
    }

    public MLResult parseMLResult(String mlOutput) {
        if (mlOutput == null || mlOutput.isEmpty()) {
            System.out.println("ML output is null or empty");
            return new MLResult(false, 0.0);
        }
        
        String[] parts = mlOutput.split(",");

        if (parts.length >= 2) {
            String boolStr = parts[0].trim();

            boolean isPhishing = Boolean.parseBoolean(boolStr);
            
            double confidence;
            try {
                confidence = Double.parseDouble(parts[1].trim());
            } catch (NumberFormatException e) {
                System.out.println("Failed to parse confidence: " + e.getMessage());
                confidence = 0.0;
            }
            return new MLResult(isPhishing, confidence);
        }
        return new MLResult(false, 0.0);
    }

    /**
     * 将节点标记为团伙成员并实时写入图库 (更新节点属性)
     * @param address 节点地址
     * @param seedAddress 关联的种子地址
     * @param g GraphTraversalSource
     */
    public void updateNodeAsGangMember(String address, String seedAddress, GraphTraversalSource g) {
        try {
            String addressLower = address.toLowerCase();
            String newValue = "gang_member_" + seedAddress;
            
            // 检查顶点是否存在
            long vertexCount = g.V()
                .has("bulkLoader.vertex.id", addressLower)
                .count()
                .next();
            
            if (vertexCount > 0) {
                // 方案1：直接使用查询更新（推荐）
                g.V()
                    .has("bulkLoader.vertex.id", addressLower)
                    .property("gang", newValue)
                    .iterate();
                
                // 提交事务（根据你的图数据库）
                if (g.tx().isOpen()) {
                    g.tx().commit();
                }
                
            } else {
                System.out.println("Vertex not found for address: " + addressLower);
            }
        } catch (Exception e) {
            System.out.println("Error updating gang member " + address + ": " + e.getMessage());
            e.printStackTrace();
            
            try {
                // 发生错误时回滚事务
                if (g.tx().isOpen()) {
                    g.tx().rollback();
                }
            } catch (Exception rollbackEx) {
                System.out.println("Rollback failed: " + rollbackEx.getMessage());
            }
        }
    }

    // --- 内部类用于表示 ML 结果 ---
    public static class MLResult {
        private final boolean isPhishing;
        private final double confidence;

        public MLResult(boolean isPhishing, double confidence) {
            this.isPhishing = isPhishing;
            this.confidence = confidence;
        }

        public boolean isPhishing() {
            return isPhishing;
        }

        public double getConfidence() {
            return confidence;
        }
    }
    // --- 新增：生成 JSON 结果的方法 ---
    
    /**
     * 遍历所有发现的成员，运行 ML 模型，并生成符合客户端协议的 JSON 字符串
     */
    public String generateResultJson(String seedAddress, Set<String> gangMembers) {
        List<Map<String, Object>> details = new ArrayList<>();
        
        System.out.println("Starting ML inference for " + gangMembers.size() + " members...");
        
        for (String member : gangMembers) {
            try {
                // 1. 提取特征
                Map<String, Object> features = extractAccountFeaturesFromGraph(member, g);
                if (features == null) {
                    // 如果无法提取特征（例如图中不存在该点），使用默认值
                    Map<String, Object> detail = new HashMap<>();
                    detail.put("address", "0x" + member);
                    detail.put("is_phishing", false);
                    detail.put("confidence", 0.0);
                    details.add(detail);
                    continue;
                }

                // 2. 运行 ML
                String mlOutput = runMLModel(features);
                MLResult result = parseMLResult(mlOutput);

                // 3. 构建单条记录
                Map<String, Object> detail = new HashMap<>();
                detail.put("address", "0x" + member); // 客户端习惯带 0x
                detail.put("is_phishing", result.isPhishing());
                detail.put("confidence", result.getConfidence());
                
                details.add(detail);
                
                // 可选：每处理 10 个打印一次进度
                if (details.size() % 10 == 0) {
                    System.out.println("Processed " + details.size() + "/" + gangMembers.size() + " members.");
                }
            } catch (Exception e) {
                System.out.println("Error processing member " + member + ": " + e.getMessage());
                // 即使出错也添加一条记录，避免整个流程中断
                Map<String, Object> detail = new HashMap<>();
                detail.put("address", "0x" + member);
                detail.put("is_phishing", false);
                detail.put("confidence", 0.0);
                detail.put("error", e.getMessage());
                details.add(detail);
            }
        }

        // 构建最终 JSON 对象
        ObjectNode rootNode = objectMapper.createObjectNode();
        rootNode.put("seed_address", "0x" + seedAddress);
        rootNode.put("total_members", gangMembers.size());
        
        // 将 List<Map> 转换为 JSON Array
        ArrayNode detailsArray = rootNode.putArray("details");
        for (Map<String, Object> item : details) {
            detailsArray.add(objectMapper.valueToTree(item));
        }

        try {
            return objectMapper.writerWithDefaultPrettyPrinter().writeValueAsString(rootNode);
        } catch (Exception e) {
            e.printStackTrace();
            return "{\"error\": \"Failed to serialize JSON\"}";
        }
    }

    // --- Main 方法修改 ---
    public static void main(String[] args) {
        if (args.length != 1) {
            System.out.println("Usage: java ... GraphBasedPhishingDetector <seed_address>");
            System.exit(1);
        }

        String seedAddress = args[0];
        System.out.println("Received seed address: " + seedAddress);

        // 标准化地址
        seedAddress = seedAddress.toLowerCase().replaceFirst("^0x", "");
        System.out.println("Processed seed address: " + seedAddress);

        JanusGraph graph = JanusGraphFactory.open("/path/to/sgbuilder-data/janus-eth-tools/experiment/experiment_GY/WeightedAPPR/IncrementalExpander-java/janusgraph-hbase-solr.properties");

        if (graph == null) {
            System.err.println("Error: JanusGraph instance is not initialized.");
            System.exit(1);
        }

        try {
            GraphBasedPhishingDetector detector = new GraphBasedPhishingDetector(graph);
            detector.ensureSchema();
            
            // 1. 执行探索，获取成员列表
            Set<String> gangMembers = detector.exploreAndDetect(seedAddress);
            
            // 2. 生成 JSON 结果 (包含 ML 预测)
            String jsonResult = detector.generateResultJson(seedAddress, gangMembers);
            
            // 3. 【关键】按照客户端协议输出结果
            System.out.println("###CHAIN_GROUP_RESULT_START###");
            System.out.println(jsonResult);
            System.out.println("###CHAIN_GROUP_RESULT_END###");
            
            System.out.println("Task finished successfully.");

        } catch (Exception e) {
            System.err.println("Fatal error during execution: " + e.getMessage());
            e.printStackTrace();
            // 即使出错，也最好输出一个空的或错误的 JSON 结构，防止客户端解析崩溃
            System.out.println("###CHAIN_GROUP_RESULT_START###");
            System.out.println("{\"error\": \"" + e.getMessage().replace("\"", "\\\"") + "\", \"total_members\": 0, \"details\": []}");
            System.out.println("###CHAIN_GROUP_RESULT_END###");
            System.exit(1);
        } finally {
            if (graph != null) {
                graph.close();
            }
        }
    }
}