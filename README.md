# SGBuilder

SGBuilder collects Ethereum transaction data, categorizes blockchain scam alerts, and expands seed-account graphs with transaction heuristics and a trained classifier. The root contains the three main Python entry points. The `experiments/` directory contains the research implementations and comparison scripts.

## Main workflow

Use Python 3.11 and run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
```

Set the applicable environment variables in the shell that runs Python.

| Variable | Used by |
| --- | --- |
| `ETHERSCAN_API_KEYS` | Collector and expansion. Comma-separated Etherscan API keys. |
| `ETH_RPC_URLS` | Collector and expansion. Comma-separated Ethereum RPC URLs. Use a provider that supports the trace methods called by the scripts. |
| `LLM_API_URL` | Categorizer. Full chat-completions endpoint URL. |
| `LLM_API_KEY` | Categorizer. API key for the configured endpoint. |
| `LLM_MODEL` | Categorizer. Model identifier accepted by the endpoint. The core default is `deepseek-v3`. |
| `SG_BUILDER_PROXY` | Optional HTTP/HTTPS proxy URL for the transaction clients. |

| Command | Local inputs and outputs |
| --- | --- |
| `python dataCollector.py` | Reads one address per line from `misc/sample_addr.txt` and writes per-address transaction CSVs to `eth/`. |
| `python accountCategorizer.py` | Reads `misc/alerts.txt` and writes `PhishCatLLM_dsv3.json`. |
| `python gangExpander.py` | Reads address keys from `Datasets/labeledScamAccounts.json` and loads `binary_phishing_model.pkl`, `feature_scaler.pkl` and `feature_columns.pkl` from `utils/`. Writes `integrated_evaluation_results.json`. |

The address lists, alerts, datasets and model files are supplied separately. The three entry points accept separate inputs. The collection and categorization scripts do not generate the labeled seed JSON or the trained model files consumed by the expander.

## Research code

| Directory | Contents |
| --- | --- |
| [`data-preparation`](experiments/data-preparation) | Transaction collection, two connected-component builders, tabular model training, and graph and heuristic analysis from PhishingCrawler. |
| [`phishcatllm`](experiments/phishcatllm) | Alert categorization, topic modeling baselines, evaluation, and the companion [Txformer experiment](experiments/phishcatllm/txformer). |
| [`weighted-appr`](experiments/weighted-appr) | Weighted graph expansion, heuristic comparisons, ground-truth integration, the Python historical expander, and the Maven/JanusGraph incremental expander. |
| [`expander-0130`](experiments/expander-0130), [`expander-0131`](experiments/expander-0131), [`expander-0131-node12`](experiments/expander-0131-node12), and [`expander-0203`](experiments/expander-0203) | Expansion snapshots and batch entry points. The January 31 snapshots use different heuristics and transaction clients. The February folder includes the node12 batch variant `run-node12.sh`. |
| [`ethereum-heist`](experiments/ethereum-heist) | EthereumHeist expansion entry points and providers. |
| [`blockchain-spider`](experiments/blockchain-spider) | BlockchainSpider/Scrapy runners for APPR, TTRRedirect and BFS. Pass `--seeds-file` to `start.py` for an alternate seed list. The older serial APPR runner is `start_legacy.py`. Upstream license and documentation are in this directory. |
| [`gang-classifier`](experiments/gang-classifier) | Dataset preparation, GNN and text baselines, and ablation scripts. |
| [`lifetime`](experiments/lifetime) | Gang lifetime analysis. |

Run a research script from its own experiment directory so its local imports resolve. Install the local `requirements.txt` where supplied. Some scripts also expect Conda/CUDA, local model files, sampled seed files, a transaction cache, or a configured JanusGraph backend. Replace any `/path/to/sgbuilder-data` placeholders with the locations of your local inputs. Batch scripts and model training require those inputs and services.

The Python entry points came from the SGBuilder-eth working copy. The data preparation and weighted expansion implementations came from the same server. The PhishCatLLM, gang-classifier and historical expander experiments came from the GPU server. The EthereumHeist and Scrapy baselines came from node12. Identical copies of the Scrapy and February expander code were consolidated.

[Original SGBuilder-eth project](https://github.com/SGBuilder-eth/SGBuilder-eth)

