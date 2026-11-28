// SG2Heuristic.java
package IncrementalExpander;

import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversalSource;
import org.apache.tinkerpop.gremlin.structure.Edge;
import org.apache.tinkerpop.gremlin.structure.Vertex;

import java.util.*;

public class SG2Heuristic {

    private final GraphBasedPhishingDetector detector;
    private static final int DYNAMIC_THRESHOLD = 10;
    private static final int MIN_GROUP_SIZE = 2; // 虽然 SG2 本身不直接用 MIN_GROUP_SIZE，但保持常量一致性

    public SG2Heuristic(GraphBasedPhishingDetector detector) {
        this.detector = detector;
        System.out.println("[DEBUG] SG2Heuristic initialized with detector instance");
    }

    /**
     * 应用 SG2 启发式规则 (中间地址聚类)
     *
     * @param currentVertex    当前正在处理的节点
     * @param relevantTxs      当前节点的相关交易边 (预处理过: native, 非零金额, 非 create)
     * @param gangMembers      已发现的团伙成员集合
     * @param checkedNeighbors 已检查过的邻居节点集合，避免重复检查
     * @param g                GraphTraversalSource
     * @return 发现的新团伙成员集合
     */
    public Set<String> apply(Vertex currentVertex, List<Edge> relevantTxs, Set<String> gangMembers, Set<String> checkedNeighbors, GraphTraversalSource g, String rootSeedAddress) {
        System.out.println("[DEBUG] Starting SG2 heuristic application");
        System.out.println("[DEBUG] Current vertex ID: " + (currentVertex.property("bulkLoader.vertex.id").value() != null ? currentVertex.property("bulkLoader.vertex.id").value().toString() : "NULL"));
        System.out.println("[DEBUG] Number of relevant transactions: " + relevantTxs.size());
        System.out.println("[DEBUG] Gang members count before: " + gangMembers.size());
        System.out.println("[DEBUG] Checked neighbors count before: " + checkedNeighbors.size());
        System.out.println("[DEBUG] Root seed address: " + rootSeedAddress);

        Set<String> newMembers = new HashSet<>();
        String currentNodeId = currentVertex.property("bulkLoader.vertex.id").value().toString();
        if (currentNodeId == null) {
            System.out.println("Warning: Current vertex has no id, skipping SG2 heuristic.");
            return newMembers;
        }

        // 需要按区块号排序所有相关交易来查找连续的模式
        List<Edge> sortedTxs = new ArrayList<>(relevantTxs);
        System.out.println("[DEBUG] Sorting " + sortedTxs.size() + " transactions by block number...");
        sortedTxs.sort((e1, e2) -> {
            Object blockObj1 = e1.property("block_number").value();
            Object blockObj2 = e2.property("block_number").value();
            String blockStr1 = blockObj1 != null ? blockObj1.toString() : "0";
            String blockStr2 = blockObj2 != null ? blockObj2.toString() : "0";
            long val1 = Long.parseLong(blockStr1);
            long val2 = Long.parseLong(blockStr2);
            System.out.println("[DEBUG] Comparing blocks: " + val1 + " vs " + val2);
            return Long.compare(val1, val2);
        });
        System.out.println("[DEBUG] Transactions sorted successfully");

        for (int i = 0; i < sortedTxs.size() - 1; i++) {
            System.out.println("[DEBUG] Processing transaction pair " + i + "/" + (sortedTxs.size() - 1));
            Edge tx1 = sortedTxs.get(i);
            Edge tx2 = sortedTxs.get(i + 1);

            Object blockObj1 = tx1.property("block_number").value();
            Object blockObj2 = tx2.property("block_number").value();
            String blockStr1 = blockObj1 != null ? blockObj1.toString() : "0";
            String blockStr2 = blockObj2 != null ? blockObj2.toString() : "0";
            long blockNum1 = Long.parseLong(blockStr1);
            long blockNum2 = Long.parseLong(blockStr2);
            
            System.out.println("[DEBUG] Transaction pair blocks: " + blockNum1 + " -> " + blockNum2);
            System.out.println("[DEBUG] Current vertex equals tx1.inVertex: " + tx1.inVertex().equals(currentVertex));
            System.out.println("[DEBUG] Current vertex equals tx2.outVertex: " + tx2.outVertex().equals(currentVertex));

            if (tx1.inVertex().equals(currentVertex) && tx2.outVertex().equals(currentVertex) &&
                Long.parseLong(blockStr2) > Long.parseLong(blockStr1)) {

                System.out.println("[DEBUG] Found valid transaction sequence for SG2 pattern");
                Object valueObj1 = tx1.property("value").value();
                Object valueObj2 = tx2.property("value").value();
                String valueStr1 = valueObj1 != null ? valueObj1.toString() : "0";
                String valueStr2 = valueObj2 != null ? valueObj2.toString() : "0";
                double inAmount = Double.parseDouble(valueStr1);
                double outAmount = Double.parseDouble(valueStr2);
                
                System.out.println("[DEBUG] In amount: " + inAmount + ", Out amount: " + outAmount);

                if (meetsSg2Condition(inAmount, outAmount)) {
                    System.out.println("[DEBUG] SG2 condition met: in=" + inAmount + ", out=" + outAmount);
                    Object idObj1 = tx1.outVertex().property("bulkLoader.vertex.id").value();
                    Object idObj2 = tx2.inVertex().property("bulkLoader.vertex.id").value();
                    String inSource = idObj1 != null ? idObj1.toString() : null;
                    String outTarget = idObj2 != null ? idObj2.toString() : null;

                    System.out.println("[DEBUG] In source: " + inSource + ", Out target: " + outTarget);

                    if (inSource == null || outTarget == null) {
                        System.out.println("[DEBUG] Skipping due to null addresses");
                        continue;
                    }
                    if (checkedNeighbors.contains(inSource) || checkedNeighbors.contains(outTarget)) {
                        System.out.println("[DEBUG] Skipping due to already checked neighbors");
                        continue;
                    }

                    // 验证 inSource
                    // --- 修改点：先提取特征，再运行模型 ---
                    System.out.println("[DEBUG] Validating inSource: " + inSource);
                    Map<String, Object> featuresInSource = detector.extractAccountFeaturesFromGraph(inSource.toLowerCase(), g);
                    System.out.println("[DEBUG] Extracted features for inSource: " + featuresInSource.keySet());
                    String mlOutputInSource = detector.runMLModel(featuresInSource); // <--- 传递特征 Map
                    System.out.println("[DEBUG] ML output for inSource: " + mlOutputInSource);
                    GraphBasedPhishingDetector.MLResult mlResultInSource = detector.parseMLResult(mlOutputInSource); // <--- 解析模型输出
                    // --- 修改点 ---
                    if (mlResultInSource == null || !mlResultInSource.isPhishing()) {
                        checkedNeighbors.add(inSource.toLowerCase());
                        System.out.println("ML model rejected inSource for SG2: " + inSource);
                        System.out.println("[DEBUG] ML result was null or not phishing: " + mlResultInSource);
                        continue;
                    } else {
                        System.out.println("[DEBUG] inSource passed ML validation: " + inSource);
                    }

                    // 验证 outTarget
                    System.out.println("[DEBUG] Validating outTarget: " + outTarget);
                    Map<String, Object> featuresOutTarget = detector.extractAccountFeaturesFromGraph(outTarget.toLowerCase(), g);
                    System.out.println("[DEBUG] Extracted features for outTarget: " + featuresOutTarget.keySet());
                    String mlOutputOutTarget = detector.runMLModel(featuresOutTarget); // <--- 传递特征 Map
                    System.out.println("[DEBUG] ML output for outTarget: " + mlOutputOutTarget);
                    GraphBasedPhishingDetector.MLResult mlResultOutTarget = detector.parseMLResult(mlOutputOutTarget); // <--- 解析模型输出
                    // --- 修改点 ---
                    if (mlResultOutTarget == null || !mlResultOutTarget.isPhishing()) {
                        checkedNeighbors.add(outTarget.toLowerCase());
                        System.out.println("ML model rejected outTarget for SG2: " + outTarget);
                        System.out.println("[DEBUG] ML result was null or not phishing: " + mlResultOutTarget);
                        continue;
                    } else {
                        System.out.println("[DEBUG] outTarget passed ML validation: " + outTarget);
                    }

                    System.out.println("[DEBUG] Verifying middle node pattern between " + inSource + " and " + outTarget);
                    Set<String> middleNodes = verifyMiddleNodePattern(inSource, outTarget, g);
                    System.out.println("[DEBUG] Found " + middleNodes.size() + " potential middle nodes");

                    boolean allMiddleValid = true;
                    Set<String> verifiedMiddleNodes = new HashSet<>();
                    for (String middleNode : middleNodes) {
                        System.out.println("[DEBUG] Checking middle node: " + middleNode);
                        if (checkedNeighbors.contains(middleNode)) {
                            System.out.println("[DEBUG] Middle node already checked: " + middleNode);
                            continue;
                        }
                        // --- 修改点：先提取特征，再运行模型 ---
                        Map<String, Object> featuresMiddle = detector.extractAccountFeaturesFromGraph(middleNode.toLowerCase(), g);
                        System.out.println("[DEBUG] Extracted features for middle node: " + featuresMiddle.keySet());
                        String mlOutputMiddle = detector.runMLModel(featuresMiddle); // <--- 传递特征 Map
                        System.out.println("[DEBUG] ML output for middle node: " + mlOutputMiddle);
                        GraphBasedPhishingDetector.MLResult mlResultMiddle = detector.parseMLResult(mlOutputMiddle); // <--- 解析模型输出
                        // --- 修改点 ---
                        if (mlResultMiddle != null && mlResultMiddle.isPhishing()) {
                            verifiedMiddleNodes.add(middleNode.toLowerCase());
                            System.out.println("[DEBUG] Middle node passed ML validation: " + middleNode);
                        } else {
                            checkedNeighbors.add(middleNode.toLowerCase());
                            System.out.println("ML model rejected middle node for SG2: " + middleNode);
                            System.out.println("[DEBUG] ML result was null or not phishing: " + mlResultMiddle);
                            allMiddleValid = false; // 可选：任何一个中间节点不通过，整个 SG2 group 失效
                            // break; // 如果需要严格要求所有中间节点都通过，取消注释
                        }
                    }

                    System.out.println("[DEBUG] All middle nodes valid: " + allMiddleValid + ", Verified middle nodes count: " + verifiedMiddleNodes.size());

                    // if (allMiddleValid && !verifiedMiddleNodes.isEmpty()) { // 要求至少有一个验证通过的中间节点
                    if (!verifiedMiddleNodes.isEmpty()) { // 要求至少有一个验证通过的中间节点
                        System.out.println("[DEBUG] Creating SG2 group...");
                        Set<String> sg2Group = new HashSet<>();
                        sg2Group.add(inSource.toLowerCase());
                        sg2Group.add(currentNodeId.toLowerCase());
                        sg2Group.add(outTarget.toLowerCase());
                        sg2Group.addAll(verifiedMiddleNodes);

                        System.out.println("[DEBUG] SG2 group created with " + sg2Group.size() + " members: " + sg2Group);

                        newMembers.addAll(sg2Group);
                        gangMembers.addAll(sg2Group);
                        
                        for (String member : sg2Group) {
                            System.out.println("[DEBUG] Updating node as gang member: " + member);
                            detector.updateNodeAsGangMember(member, rootSeedAddress, g);
                        }
                        System.out.println("SG2 heuristic found group: " + sg2Group);
                    } else {
                        System.out.println("[DEBUG] SG2 conditions not fully met - allMiddleValid: " + allMiddleValid + ", verifiedMiddleNodes empty: " + verifiedMiddleNodes.isEmpty());
                    }
                } else {
                    System.out.println("[DEBUG] SG2 condition NOT met for amounts: in=" + inAmount + ", out=" + outAmount);
                }
            } else {
                System.out.println("[DEBUG] Transaction pair does not meet SG2 pattern requirements");
            }
        }
        
        System.out.println("[DEBUG] SG2 heuristic completed");
        System.out.println("[DEBUG] New members added: " + newMembers.size());
        System.out.println("[DEBUG] Total gang members after: " + gangMembers.size());
        System.out.println("[DEBUG] Total checked neighbors after: " + checkedNeighbors.size());
        return newMembers;
    }

    private boolean meetsSg2Condition(double inAmount, double outAmount) {
        double diff = inAmount - outAmount;
        double minVal = Math.min(inAmount, outAmount);
        boolean result = diff >= 0 && minVal >= diff * DYNAMIC_THRESHOLD;
        System.out.println("[DEBUG] SG2 condition check: in=" + inAmount + ", out=" + outAmount + ", diff=" + diff + ", minVal=" + minVal + ", threshold=" + (diff * DYNAMIC_THRESHOLD) + ", result=" + result);
        return result;
    }

    private Set<String> verifyMiddleNodePattern(String inSource, String outTarget, GraphTraversalSource g) {
        System.out.println("[DEBUG] Starting middle node verification for " + inSource + " -> " + outTarget);
        // 通过图遍历找到 inSource 的所有 out 边的目标节点
        Set<String> sourceTargets = new HashSet<>();
        try {
            System.out.println("[DEBUG] Querying outgoing edges from source: " + inSource);
            List<Vertex> targetsFromSource = g.V().has("bulkLoader.vertex.id", inSource).outE().inV().toList();
            System.out.println("[DEBUG] Found " + targetsFromSource.size() + " outgoing connections from source");
            for (Vertex v : targetsFromSource) {
                Object idObj = v.property("bulkLoader.vertex.id").value();
                String idStr = idObj != null ? idObj.toString() : null;
                if (idStr != null) {
                    sourceTargets.add(idStr);
                }
            }
            System.out.println("[DEBUG] Source targets: " + sourceTargets);
        } catch (Exception e) {
            // 如果遍历过程中出错（例如节点不存在），返回空集合
            System.out.println("Error finding targets from source " + inSource + ": " + e.getMessage());
            e.printStackTrace(); // 添加堆栈跟踪
            return Collections.emptySet();
        }

        // 通过图遍历找到 outTarget 的所有 in 边的源节点
        Set<String> targetSources = new HashSet<>();
        try {
            System.out.println("[DEBUG] Querying incoming edges to target: " + outTarget);
            List<Vertex> sourcesToTarget = g.V().has("bulkLoader.vertex.id", outTarget).inE().outV().toList();
            System.out.println("[DEBUG] Found " + sourcesToTarget.size() + " incoming connections to target");
            for (Vertex v : sourcesToTarget) {
                Object idObj = v.property("bulkLoader.vertex.id").value();
                String idStr = idObj != null ? idObj.toString() : null;
                if (idStr != null) {
                    targetSources.add(idStr);
                }
            }
            System.out.println("[DEBUG] Target sources: " + targetSources);
        } catch (Exception e) {
            // 如果遍历过程中出错（例如节点不存在），返回空集合
            System.out.println("Error finding sources to target " + outTarget + ": " + e.getMessage());
            e.printStackTrace(); // 添加堆栈跟踪
            return Collections.emptySet();
        }

        // 求交集
        int originalSize = sourceTargets.size();
        sourceTargets.retainAll(targetSources);
        System.out.println("[DEBUG] Intersection of source targets and target sources: " + sourceTargets + " (from " + originalSize + " to " + sourceTargets.size() + ")");
        return sourceTargets;
    }
}