// SG1Heuristic.java
package IncrementalExpander;

import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversalSource;
import org.apache.tinkerpop.gremlin.structure.Edge;
import org.apache.tinkerpop.gremlin.structure.Vertex;

import java.util.*;

public class SG1Heuristic {

    private final GraphBasedPhishingDetector detector;
    private static final int DYNAMIC_THRESHOLD = 10;
    private static final int MIN_GROUP_SIZE = 2;

    public SG1Heuristic(GraphBasedPhishingDetector detector) {
        this.detector = detector;
    }

    /**
     * 应用 SG1 启发式规则 (存款地址聚类)
     *
     * @param currentVertex    当前正在处理的节点
     * @param relevantTxs      当前节点的相关交易边 (预处理过: native, 非零金额, 非 create)
     * @param gangMembers      已发现的团伙成员集合
     * @param checkedNeighbors 已检查过的邻居节点集合，避免重复检查
     * @param g                GraphTraversalSource
     * @return 发现的新团伙成员集合
     */
    public Set<String> apply(Vertex currentVertex, List<Edge> relevantTxs, Set<String> gangMembers, Set<String> checkedNeighbors, GraphTraversalSource g, String rootSeedAddress) {
        Set<String> newMembers = new HashSet<>();
        String currentNodeId = currentVertex.property("bulkLoader.vertex.id").value().toString();
        if (currentNodeId == null) {
            System.out.println("Warning: Current vertex has no bulkLoader.vertex.id, skipping SG1 heuristic.");
            return newMembers;
        }

        // 分离入账和出账
        List<Edge> inTxs = relevantTxs.stream()
                .filter(e -> e.inVertex().equals(currentVertex)) // 边的目标是当前节点
                .collect(java.util.stream.Collectors.toList());
        List<Edge> outTxs = relevantTxs.stream()
                .filter(e -> e.outVertex().equals(currentVertex)) // 边的源是当前节点
                .collect(java.util.stream.Collectors.toList());

        inTxs.sort((e1, e2) -> {
            Object blockObj1 = e1.property("block_number").value();
            Object blockObj2 = e2.property("block_number").value();
            String blockStr1 = blockObj1 != null ? blockObj1.toString() : "0";
            String blockStr2 = blockObj2 != null ? blockObj2.toString() : "0";
            return Long.compare(Long.parseLong(blockStr1), Long.parseLong(blockStr2));
        });
        outTxs.sort((e1, e2) -> {
            Object blockObj1 = e1.property("block_number").value();
            Object blockObj2 = e2.property("block_number").value();
            String blockStr1 = blockObj1 != null ? blockObj1.toString() : "0";
            String blockStr2 = blockObj2 != null ? blockObj2.toString() : "0";
            return Long.compare(Long.parseLong(blockStr1), Long.parseLong(blockStr2));
        });

        // 构建区块号到入账交易的映射
        Map<Long, List<Edge>> inBlockMap = new HashMap<>();
        for (Edge edge : inTxs) {
            Object blockObj = edge.property("block_number").value();
            String blockStr = blockObj != null ? blockObj.toString() : "0";
            long blockNum = Long.parseLong(blockStr);
            inBlockMap.computeIfAbsent(blockNum, k -> new ArrayList<>()).add(edge);
        }

        // 检查出账交易
        for (int i = 0; i < outTxs.size() - 1; i++) {
            Edge outTx = outTxs.get(i);
            Object valueObj = outTx.property("value").value();
            String valueStr = valueObj != null ? valueObj.toString() : "0";
            double outAmount = Double.parseDouble(valueStr);
            Object blockObj = outTx.property("block_number").value();
            String blockStr = blockObj != null ? blockObj.toString() : "0";
            long blockNum = Long.parseLong(blockStr);

            // 查找之前的入账交易
            List<Edge> prevInTxs = new ArrayList<>();
            for (Map.Entry<Long, List<Edge>> entry : inBlockMap.entrySet()) {
                if (entry.getKey() < blockNum) {
                    prevInTxs.addAll(entry.getValue());
                }
            }

            // 计算入账总额和来源
            double inAmount = prevInTxs.stream().mapToDouble(e -> {
                Object valObj = e.property("value").value();
                String valStr = valObj != null ? valObj.toString() : "0";
                return Double.parseDouble(valStr);
            }).sum();
            Set<String> inSources = prevInTxs.stream()
                    .map(e -> {
                        Object idObj = e.outVertex().property("bulkLoader.vertex.id").value();
                        return idObj != null ? idObj.toString() : null;
                    })
                    .filter(Objects::nonNull)
                    .collect(java.util.stream.Collectors.toSet());

            // SG1 条件验证
            if (inSources.size() >= MIN_GROUP_SIZE && meetsSg1Condition(inAmount, outAmount)) {
                boolean allSourcesValid = true;
                Set<String> verifiedSources = new HashSet<>();
                for (String source : inSources) {
                    if (checkedNeighbors.contains(source)) {
                        allSourcesValid = false;
                        break;
                    }
                    // --- 修改点：先提取特征，再运行模型 ---
                    Map<String, Object> features = detector.extractAccountFeaturesFromGraph(source.toLowerCase(), g);
                    String mlOutput = detector.runMLModel(features); // <--- 传递特征 Map
                    GraphBasedPhishingDetector.MLResult mlResult = detector.parseMLResult(mlOutput); // <--- 解析模型输出
                    // --- 修改点 ---
                    if (mlResult != null && mlResult.isPhishing()) {
                        verifiedSources.add(source.toLowerCase());
                    } else {
                        checkedNeighbors.add(source.toLowerCase());
                        allSourcesValid = false;
                        System.out.println("ML model rejected source for SG1: " + source);
                        break; // 任何一个不通过，整个 group 失效
                    }
                }
                if (allSourcesValid && !verifiedSources.isEmpty()) {
                    newMembers.addAll(verifiedSources);
                    gangMembers.addAll(verifiedSources);
                    for (String vSource : verifiedSources) {
                        detector.updateNodeAsGangMember(vSource, rootSeedAddress, g);
                    }
                    System.out.println("SG1 heuristic found group: " + verifiedSources);
                }
            }
        }
        return newMembers;
    }

    private boolean meetsSg1Condition(double inAmount, double outAmount) {
        double diff = Math.abs(inAmount - outAmount);
        double minVal = Math.min(inAmount, outAmount);
        return minVal >= diff * DYNAMIC_THRESHOLD;
    }
}