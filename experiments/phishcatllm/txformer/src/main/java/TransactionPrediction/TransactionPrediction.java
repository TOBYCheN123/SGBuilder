package TransactionPrediction;

import org.apache.tinkerpop.gremlin.driver.Client;
import org.apache.tinkerpop.gremlin.driver.Cluster;
import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversalSource;
import org.apache.tinkerpop.gremlin.structure.Graph;
import org.apache.tinkerpop.gremlin.structure.Vertex;
import org.apache.tinkerpop.gremlin.structure.Edge;
import org.apache.tinkerpop.gremlin.driver.remote.DriverRemoteConnection;
import org.apache.tinkerpop.gremlin.process.traversal.AnonymousTraversalSource;
import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.GraphTraversal;
import org.apache.tinkerpop.gremlin.process.traversal.dsl.graph.__;
import org.apache.tinkerpop.gremlin.process.traversal.P;
import org.janusgraph.core.schema.JanusGraphManagement;
import org.janusgraph.core.schema.JanusGraphIndex;
import org.janusgraph.core.schema.SchemaAction;
import org.janusgraph.core.*;
import org.janusgraph.graphdb.database.StandardJanusGraph;
import org.janusgraph.graphdb.database.util.*;
import org.apache.tinkerpop.gremlin.structure.Direction;

import java.io.*;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class TransactionPrediction {

    public static void main(String[] args) {
        System.out.println("Enter Main");
        if (args.length != 1) {
            System.out.println("Usage: java TransactionPrediction <transaction_hash>");
            System.exit(1);
        }

        String txHash = args[0];
        String graphConfig = System.getenv().getOrDefault("TXFORMER_GRAPH_CONFIG", "janusgraph-hbase-solr.properties");

        System.out.println("Start Add Property");

        // 确保图中存在必要的属性
        addProperty(graphConfig);

        System.out.println("Processing transaction: " + txHash);

        // 查询图中是否存在指定交易哈希的边
        boolean edgeExists = checkEdgeExists(txHash, graphConfig);
        if (!edgeExists) {
            System.out.println("No edges found with external_tx: " + txHash);
            return;
        }

        System.out.println("Found edges with external_tx: " + txHash);

        // 运行Python脚本获取预测结果
        String[] predictionResult = runPythonScript(txHash);
        if (predictionResult == null) {
            System.out.println("Failed to get prediction result from Python script");
            return;
        }

        String prediction = predictionResult[0];
        String probability = predictionResult[1];

        System.out.println("Prediction: " + prediction);
        System.out.println("Probability: " + probability);

        // 将预测结果写回图中的边
        updateEdgeProperties(txHash, prediction, probability, graphConfig);

        System.out.println("Successfully updated edges with prediction results");
    }

    /**
     * 检查图中是否存在external_tx为指定交易哈希的边
     */
    private static boolean checkEdgeExists(String txHash, String graphConfig) {
        JanusGraph graph = JanusGraphFactory.open(graphConfig);
        GraphTraversalSource g = graph.traversal();

        try {
            // 查找所有external_tx属性等于给定交易哈希的边
            long edgeCount = g.E()
                .has("external_tx", txHash)
                .count()
                .next();

            return edgeCount > 0;
        } catch (Exception e) {
            System.out.println("Error checking edge existence: " + e.getMessage());
            return false;
        } finally {
            graph.close();
        }
    }

    /**
     * 运行Python脚本并解析输出
     */
    private static String[] runPythonScript(String txHash) {
        try {
            String python = System.getenv().getOrDefault("TXFORMER_PYTHON", "python");
            ProcessBuilder processBuilder = new ProcessBuilder(python, "txformer.py", txHash);
            processBuilder.redirectErrorStream(true);
            
            Process process = processBuilder.start();
            
            // 设置超时时间（例如300秒）
            boolean finished = process.waitFor(300, TimeUnit.SECONDS);
            if (!finished) {
                process.destroyForcibly();
                System.out.println("Python script execution timed out");
                return null;
            }
            
            BufferedReader reader = new BufferedReader(new InputStreamReader(process.getInputStream()));
            String line;
            String prediction = null;
            String probability = null;
            
            Pattern predictionPattern = Pattern.compile(".*-\\s*Prediction:\\s*(\\w+).*");
            Pattern probabilityPattern = Pattern.compile(".*-\\s*Probability:\\s*([0-9.]+).*");
            
            while ((line = reader.readLine()) != null) {
                System.out.println(line); // 打印输出以便调试
                
                // 查找Prediction
                if (prediction == null) {
                    Matcher predMatcher = predictionPattern.matcher(line.trim());
                    if (predMatcher.matches()) {
                        prediction = predMatcher.group(1);
                    }
                }
                
                // 查找Probability
                if (probability == null) {
                    Matcher probMatcher = probabilityPattern.matcher(line.trim());
                    if (probMatcher.matches()) {
                        probability = probMatcher.group(1);
                    }
                }
                
                // 如果都找到了就退出循环
                if (prediction != null && probability != null) {
                    break;
                }
            }
            
            if (prediction != null && probability != null) {
                return new String[]{prediction, probability};
            } else {
                System.out.println("Could not extract prediction and probability from output");
                return null;
            }
            
        } catch (Exception e) {
            System.out.println("Error running Python script: " + e.getMessage());
            e.printStackTrace();
            return null;
        }
    }

    /**
     * 更新图中指定交易哈希的边的属性
     */
    private static void updateEdgeProperties(String txHash, String prediction, String probability, String graphConfig) {
        JanusGraph graph = JanusGraphFactory.open(graphConfig);
        GraphTraversalSource g = graph.traversal();

        try {
            // 查找所有external_tx属性等于给定交易哈希的边并更新属性
            g.E()
                .has("external_tx", txHash)
                .property("prediction", prediction)
                .property("probability", Double.parseDouble(probability))
                .iterate();

            graph.tx().commit();
            System.out.println("Successfully updated edges with tx_hash: " + txHash);
        } catch (Exception e) {
            System.out.println("Error updating edge properties: " + e.getMessage());
            graph.tx().rollback();
        } finally {
            graph.close();
        }
    }

    /**
     * 添加必要的属性和索引
     */
    private static void addProperty(String propertyFile) {
        JanusGraph graph = JanusGraphFactory.open(propertyFile);

        try {
            JanusGraphManagement m = graph.openManagement();
            
            // 检查并创建prediction属性
            org.janusgraph.core.PropertyKey predictionKey = m.getPropertyKey("prediction");
            if (predictionKey == null) {
                predictionKey = m.makePropertyKey("prediction").dataType(String.class).make();
            }
            
            // 检查并创建probability属性
            org.janusgraph.core.PropertyKey probabilityKey = m.getPropertyKey("probability");
            if (probabilityKey == null) {
                probabilityKey = m.makePropertyKey("probability").dataType(Double.class).make();
            }
            
            // 创建prediction索引
            JanusGraphIndex predictionIndex = m.getGraphIndex("predictionIndex");
            if (predictionIndex == null) {
                m.buildIndex("predictionIndex", org.apache.tinkerpop.gremlin.structure.Edge.class)
                    .addKey(predictionKey)
                    .buildCompositeIndex();
            }
            
            // 创建probability索引
            JanusGraphIndex probabilityIndex = m.getGraphIndex("probabilityIndex");
            if (probabilityIndex == null) {
                m.buildIndex("probabilityIndex", org.apache.tinkerpop.gremlin.structure.Edge.class)
                    .addKey(probabilityKey)
                    .buildCompositeIndex();
            }
                        
            m.commit();
            System.out.println("Added properties and indexes successfully");
        } catch (Exception e) {
            System.out.println("Error adding properties: " + e.getMessage());
            graph.tx().rollback();
        } finally {
            graph.close();
        }
    }
}