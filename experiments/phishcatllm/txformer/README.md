# Txformer companion experiment

The Python entry point uses an Ethereum transaction trace and local model weights to predict a transaction category. Run it from this directory using an environment with PyTorch, NumPy, tqdm, requests, and Web3.py.

Set `TXFORMER_RPC_URL` to an Ethereum RPC URL that supports the transaction trace method used by the script. Set `TXFORMER_MODEL_DIR` to the directory containing the matching encoder, three decoders, vocabulary, and embedding files. The Python configuration lists their expected names. Run `python txformer.py TRANSACTION_HASH`. Optional `TXFORMER_TEMP_DIR` and `TXFORMER_RESULT_DIR` override the default scratch and result directories.

The Java wrapper invokes the Python entry point and writes its prediction to the corresponding edge in a configured JanusGraph database. Set `TXFORMER_GRAPH_CONFIG` to the intended JanusGraph properties file and `TXFORMER_PYTHON` to the Python executable if it differs from `python`. Run the wrapper from this directory. The Maven project and a local JanusGraph configuration template are included.

