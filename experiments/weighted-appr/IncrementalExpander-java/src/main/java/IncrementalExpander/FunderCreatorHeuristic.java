// FunderCreatorHeuristic.java
package IncrementalExpander;

import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversalSource;
import org.apache.tinkerpop.gremlin.structure.Edge;
import org.apache.tinkerpop.gremlin.structure.Vertex;
import org.apache.tinkerpop.gremlin.structure.Property;

import java.util.*;
import java.util.stream.Collectors;

public class FunderCreatorHeuristic {

    private final GraphBasedPhishingDetector detector;

    public FunderCreatorHeuristic(GraphBasedPhishingDetector detector) {
        this.detector = detector;
    }

    /**
     * 应用 Funder 和 Creator 启发式规则
     *
     * @param currentVertex    当前正在处理的节点
     * @param allTxs           当前节点的所有交易边 (包括 CREATE 类型)
     * @param processedNodes   已处理的节点集合
     * @param gangMembers      已发现的团伙成员集合
     * @param checkedNeighbors 已检查过的邻居节点集合，避免重复检查
     * @param g                GraphTraversalSource
     * @return 发现的新团伙成员集合
     */
    public Set<String> apply(Vertex currentVertex, List<Edge> allTxs, Set<String> processedNodes, Set<String> gangMembers, Set<String> checkedNeighbors, GraphTraversalSource g, String rootSeedAddress) {
        Set<String> newMembers = new HashSet<>();

        String currentNodeId = currentVertex.property("bulkLoader.vertex.id").value().toString();
        if (currentNodeId == null) {
            System.out.println("Warning: Current vertex has no bulkLoader.vertex.id, skipping FunderCreator heuristic.");
            return newMembers;
        }

        // --- 1. Creator Heuristic ---
        for (Edge edge : allTxs) {
            String edgeType = getPropertyValueSafely(edge, "type", "");
            if ("CREATE".equalsIgnoreCase(edgeType)) {
                // 获取 source 和 target
                Object sourceIdObj = edge.outVertex().property("bulkLoader.vertex.id").value();
                Object targetIdObj = edge.inVertex().property("bulkLoader.vertex.id").value();
                String sourceId = sourceIdObj != null ? sourceIdObj.toString() : null;
                String targetId = targetIdObj != null ? targetIdObj.toString() : null;

                // 检查 Source
                if (sourceId != null && !processedNodes.contains(sourceId) && !checkedNeighbors.contains(sourceId)) {
                    // --- 修改点：先提取特征，再运行模型 ---
                    Map<String, Object> features = detector.extractAccountFeaturesFromGraph(sourceId.toLowerCase(), g);
                    String mlOutput = detector.runMLModel(features); // <--- 传递特征 Map
                    GraphBasedPhishingDetector.MLResult mlResult = detector.parseMLResult(mlOutput); // <--- 解析模型输出
                    // --- 修改点 ---
                    if (mlResult != null && mlResult.isPhishing()) {
                        newMembers.add(sourceId.toLowerCase());
                        gangMembers.add(sourceId.toLowerCase());
                        detector.updateNodeAsGangMember(sourceId, rootSeedAddress, g);
                        System.out.println("Added member via CREATE heuristic (source): " + sourceId);
                    } else {
                        checkedNeighbors.add(sourceId.toLowerCase());
                        System.out.println("ML model rejected CREATE source: " + sourceId);
                    }
                }

                // 检查 Target
                if (targetId != null && !processedNodes.contains(targetId) && !checkedNeighbors.contains(targetId)) {
                    // --- 修改点：先提取特征，再运行模型 ---
                    Map<String, Object> features = detector.extractAccountFeaturesFromGraph(targetId.toLowerCase(), g);
                    String mlOutput = detector.runMLModel(features); // <--- 传递特征 Map
                    GraphBasedPhishingDetector.MLResult mlResult = detector.parseMLResult(mlOutput); // <--- 解析模型输出
                    // --- 修改点 ---
                    if (mlResult != null && mlResult.isPhishing()) {
                        newMembers.add(targetId.toLowerCase());
                        gangMembers.add(targetId.toLowerCase());
                        detector.updateNodeAsGangMember(targetId, rootSeedAddress, g);
                        System.out.println("Added member via CREATE heuristic (target): " + targetId);
                    } else {
                        checkedNeighbors.add(targetId.toLowerCase());
                        System.out.println("ML model rejected CREATE target: " + targetId);
                    }
                }
            }
        }

        // --- 2. Funder Heuristic (修改后) ---
        // 获取当前节点的所有出边
        List<Edge> currentVertexOutEdges = detector.getEdgesForNode(currentVertex, g).stream()
                .filter(e -> e.outVertex().equals(currentVertex)) // 当前节点是 source
                .collect(Collectors.toList());

        for (Edge edge : currentVertexOutEdges) {
            Object targetIdObj = edge.inVertex().property("bulkLoader.vertex.id").value();
            String targetId = targetIdObj != null ? targetIdObj.toString() : null;

            if (targetId != null && !checkedNeighbors.contains(targetId) && !processedNodes.contains(targetId)) {
                System.out.println("Found potential funding edge from " + currentNodeId + " to " + targetId);

                // --- 新增逻辑：查找 targetId 的最早一笔 native 非零非 create 交易 ---
                // 需要再次查询目标节点的所有相关边来确定最早的交易
                List<Edge> targetAllTxs = detector.getEdgesForNode(edge.inVertex(), g); // 获取目标顶点的所有边

                // 预处理目标节点的交易边 (类似 GraphBasedPhishingDetector.preprocessTxEdges)
                List<Edge> targetRelevantTxs = targetAllTxs.stream()
                        .filter(e -> {
                            String typeStr = getPropertyValueSafely(e, "type", "");
                            String valueStr = getPropertyValueSafely(e, "value", "0");
                            return !"0".equals(valueStr) && !"CREATE".equalsIgnoreCase(typeStr);
                        })
                        .collect(Collectors.toList());

                // 按 block_number 排序，找到最早的交易
                Edge firstRelevantTx = targetRelevantTxs.stream()
                        .filter(e -> e.property("block_number").value() != null) // 确保 block_number 存在
                        .min(Comparator.comparing(e -> { // 使用 min 找到最小的 block_number
                            Object blockObj = e.property("block_number").value();
                            try {
                                return Long.parseLong(blockObj.toString());
                            } catch (NumberFormatException ex) {
                                return Long.MAX_VALUE; // 如果解析失败，视为最大值，排到最后
                            }
                        }))
                        .orElse(null); // 如果没有符合条件的交易，则为 null

                if (firstRelevantTx != null) {
                    // 检查最早交易的源节点是否是当前节点
                    Vertex firstTxSource = firstRelevantTx.outVertex(); // outVertex 是 source
                    String firstTxSourceId = firstTxSource.property("bulkLoader.vertex.id").value().toString();

                    if (currentNodeId.equals(firstTxSourceId)) {
                        System.out.println("Confirmed " + currentNodeId + " funded " + targetId + " (first relevant tx source matches).");
                        // --- 修改点：先提取特征，再运行模型 ---
                        Map<String, Object> features = detector.extractAccountFeaturesFromGraph(targetId.toLowerCase(), g);
                        String mlOutput = detector.runMLModel(features);
                        GraphBasedPhishingDetector.MLResult mlResult = detector.parseMLResult(mlOutput);
                        // --- 修改点 ---
                        if (mlResult != null && mlResult.isPhishing()) {
                            newMembers.add(targetId.toLowerCase());
                            gangMembers.add(targetId.toLowerCase());
                            detector.updateNodeAsGangMember(targetId, rootSeedAddress, g);
                            System.out.println("ML model approved funded node: " + targetId);
                        } else {
                            checkedNeighbors.add(targetId.toLowerCase());
                            System.out.println("ML model rejected funded node: " + targetId);
                        }
                    }
                }
            }
        }

        return newMembers;
    }

    // 在类中添加辅助方法
    private String getPropertyValueSafely(Edge edge, String propertyName, String defaultValue) {
        try {
            Property<Object> prop = edge.property(propertyName);
            if (prop.isPresent()) {
                return prop.value().toString();
            }
        } catch (IllegalStateException e) {
            // 属性不存在
        }
        return defaultValue;
    }
}