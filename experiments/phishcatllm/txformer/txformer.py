import os
import json
import requests
from web3 import Web3
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from datetime import datetime

# ====================== 配置部分 ======================
class Config:
    def __init__(self):
        self.rpc_url = os.environ['TXFORMER_RPC_URL']
        
        model_dir = os.environ['TXFORMER_MODEL_DIR']
        self.TEMP_DIR = os.getenv('TXFORMER_TEMP_DIR', './tmp')
        self.RESULT_DIR = os.getenv('TXFORMER_RESULT_DIR', './results')
        os.makedirs(self.TEMP_DIR, exist_ok=True)
        os.makedirs(self.RESULT_DIR, exist_ok=True)
        
        # 模型路径配置
        self.decoder_model_paths = {
            'short': os.path.join(model_dir, 'best_decoder_model_input_short_2.pth'),
            'medium': os.path.join(model_dir, 'best_decoder_model_input_medium_2.pth'),
            'long': os.path.join(model_dir, 'best_decoder_model_input_long_2.pth')
        }
        self.encoder_model_path = os.path.join(model_dir, 'best_encoder_input_em_2.pth')
        
        # 词汇表和词向量路径
        self.vocab_file = os.path.join(model_dir, 'asm2vec_vocab.txt')
        self.embedding_file = os.path.join(model_dir, 'asm2vec_v_vectors.npy')
        
        # 模型参数
        self.batch_size = 32
        self.embed_dim = 64
        self.num_heads = 4
        self.num_layers = 3
        self.hidden_dim = 1024
        self.chunk_size = 128
        
        # 模型选择阈值
        self.short_threshold = 8192
        self.medium_threshold = 16384
        
        # 不同模型的max_seq_len
        self.model_configs = {
            'short': {'max_seq_len': 8192, 'num_chunks': 8192 // 128},
            'medium': {'max_seq_len': 16384, 'num_chunks': 16384 // 128},
            'long': {'max_seq_len': 32768, 'num_chunks': 32768 // 128}
        }
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ====================== 模型定义 ======================
class ChunkProcessor(nn.Module):
    def __init__(self, config, embedding_matrix):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding.from_pretrained(embedding_matrix, freeze=False)
        encoder_layer = nn.TransformerEncoderLayer(
            config.embed_dim, 
            config.num_heads, 
            config.hidden_dim
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, config.num_layers)
        
    def forward(self, chunk):
        chunk = self.embedding(chunk)
        chunk = chunk.permute(1, 0, 2)
        transformer_output = self.transformer_encoder(chunk)
        return transformer_output.permute(1, 0, 2)

class DecoderModel(nn.Module):
    def __init__(self, config, num_chunks):
        super().__init__()
        self.config = config
        self.positional_encoding = nn.Parameter(
            torch.zeros(num_chunks, config.embed_dim)
        )
        nn.init.normal_(self.positional_encoding, mean=0.0, std=0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            config.embed_dim, 
            config.num_heads, 
            config.hidden_dim,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, config.num_layers)
        
        self.classifier = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 2)
        )
    
    def forward(self, x):
        x = x + self.positional_encoding.unsqueeze(0)
        x = x.permute(1, 0, 2)
        transformer_output = self.transformer_encoder(x)
        pooled = transformer_output.mean(dim=0)
        logits = self.classifier(pooled)
        return logits

# ====================== 辅助函数 ======================
def load_vocab_and_embeddings(config):
    """加载词汇表和预训练的词向量"""
    with open(config.vocab_file, 'r') as f:
        vocab_list = [line.strip() for line in f if line.strip()]
    
    vocab = {opcode: i+1 for i, opcode in enumerate(vocab_list)}
    vocab['<pad>'] = 0
    
    embeddings = np.load(config.embedding_file)
    embed_dim = embeddings.shape[1]
    
    embedding_matrix = np.zeros((len(vocab), embed_dim))
    for opcode, idx in vocab.items():
        if opcode != '<pad>' and idx-1 < len(embeddings):
            embedding_matrix[idx] = embeddings[idx-1]
    
    return vocab, torch.FloatTensor(embedding_matrix), embed_dim

def get_transaction_trace(tx_hash, w3):
    """获取交易的完整trace"""
    # 调用 debug_traceTransaction（保留所有必要信息）
    trace_params = {
        "enableMemory": True,
        "enableReturnData": True,
        "disableStorage": False,
        "disableStack": False
    }
    
    payload = {
        "jsonrpc": "2.0",
        "method": "debug_traceTransaction",
        "params": [tx_hash, trace_params],
        "id": 1
    }
    
    response = w3.provider.make_request(payload['method'], payload['params'])
    
    # 提取所有操作步骤
    if 'result' in response and 'structLogs' in response['result']:
        return response['result']['structLogs']
    
    return None

def extract_opcodes(trace):
    """从trace中提取opcode序列"""
    opcodes = []
    for step in trace:
        opcode = step.get('op')
        if opcode:
            opcodes.append(opcode)
    return opcodes

def save_opcodes_to_file(tx_hash, opcodes, config):
    """保存opcode序列到临时文件"""
    opcode_file = os.path.join(config.TEMP_DIR, f"opcodes_{tx_hash}.json")
    
    with open(opcode_file, 'w') as f:
        json.dump({
            'tx_hash': tx_hash,
            'opcodes': opcodes,
            'opcode_count': len(opcodes)
        }, f, indent=2)
    
    return opcode_file

def predict_transaction(opcodes, vocab, chunk_processor, decoders, config):
    """预测单个交易"""
    # 转换为索引序列
    seq_indices = [vocab.get(opcode, 0) for opcode in opcodes]
    length = len(seq_indices)
    
    # 根据长度选择模型类型
    if length < config.short_threshold:
        model_type = 'short'
    elif length < config.medium_threshold:
        model_type = 'medium'
    else:
        model_type = 'long'
    
    # 获取当前模型类型的配置
    model_config = config.model_configs[model_type]
    max_seq_len = model_config['max_seq_len']
    num_chunks = model_config['num_chunks']
    
    # 填充或截断序列
    if len(seq_indices) < max_seq_len:
        padding = [0] * (max_seq_len - len(seq_indices))
        seq_indices = seq_indices + padding
    else:
        seq_indices = seq_indices[:max_seq_len]
    
    # 转换为chunks
    chunks = torch.tensor(seq_indices).view(num_chunks, config.chunk_size)
    
    # 使用ChunkProcessor处理每个chunk
    with torch.no_grad():
        chunk_features = []
        for i in range(num_chunks):
            chunk = chunks[i].unsqueeze(0).to(config.device)
            processed_chunk = chunk_processor(chunk)
            pooled = processed_chunk.mean(dim=1)
            chunk_features.append(pooled.squeeze(0).cpu())
        
        feature_sequence = torch.stack(chunk_features).unsqueeze(0).to(config.device)
    
    # 使用对应的decoder模型进行预测
    with torch.no_grad():
        outputs = decoders[model_type](feature_sequence)
        _, predicted = torch.max(outputs.data, 1)
        probability = torch.softmax(outputs, dim=1)[0][1].item()  # 获取异常概率
    
    return predicted.item(), probability

def save_transaction_result(tx_hash, result, config):
    """保存单个交易的预测结果到结果文件"""
    result_file = os.path.join(config.RESULT_DIR, f"transaction_result_{tx_hash}.json")
    
    # 准备要保存的数据
    result_data = {
        'tx_hash': tx_hash,
        'timestamp': datetime.now().isoformat(),
        'result': result
    }
    
    # 写入文件
    with open(result_file, 'w') as f:
        json.dump(result_data, f, indent=2)
    
    print(f"Saved transaction result to {result_file}")

# ====================== 主流程 ======================
def process_transaction(tx_hash):
    config = Config()
    
    # 初始化Web3
    w3 = Web3(Web3.HTTPProvider(config.rpc_url))
    
    # 加载词汇表和词向量
    print("Loading vocab and embeddings...")
    vocab, embedding_matrix, embed_dim = load_vocab_and_embeddings(config)
    config.embed_dim = embed_dim  # 确保embed_dim一致
    
    # 初始化ChunkProcessor
    print("Initializing ChunkProcessor...")
    chunk_processor = ChunkProcessor(config, embedding_matrix)
    if os.path.exists(config.encoder_model_path):
        chunk_processor.load_state_dict(torch.load(config.encoder_model_path))
    chunk_processor = chunk_processor.to(config.device)
    chunk_processor.eval()
    
    # 初始化Decoder模型
    print("Initializing DecoderModels...")
    decoders = {}
    for model_type, model_path in config.decoder_model_paths.items():
        model_config = config.model_configs[model_type]
        decoders[model_type] = DecoderModel(config, model_config['num_chunks']).to(config.device)
        if os.path.exists(model_path):
            decoders[model_type].load_state_dict(torch.load(model_path))
        decoders[model_type].eval()
    
    print(f"\nProcessing transaction {tx_hash}...")
    
    # 获取交易trace
    trace = get_transaction_trace(tx_hash, w3)
    if not trace:
        print(f"Error: Failed to get trace for transaction {tx_hash}")
        return
    
    # 提取opcode序列
    opcodes = extract_opcodes(trace)
    
    # 保存opcode序列到临时文件
    opcode_file = save_opcodes_to_file(tx_hash, opcodes, config)
    
    # 预测交易
    try:
        prediction, probability = predict_transaction(opcodes, vocab, chunk_processor, decoders, config)
        result = {
            'tx_hash': tx_hash,
            'prediction': 'abnormal' if prediction == 1 else 'normal',
            'probability': probability,
            'opcode_count': len(opcodes),
            'opcode_file': opcode_file
        }
        
        # 打印预测结果
        print(f"\nPrediction results for transaction {tx_hash}:")
        print(f"- Prediction: {result['prediction']}")
        print(f"- Probability: {result['probability']:.4f}")
        print(f"- Opcode count: {result['opcode_count']}")
        print(f"- Opcode file: {result['opcode_file']}")
        
        # 保存结果到文件
        save_transaction_result(tx_hash, result, config)
        
        return result
        
    except Exception as e:
        print(f"Error predicting transaction {tx_hash}: {e}")
        return None

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Process Ethereum transaction and predict transaction type.')
    parser.add_argument('tx_hash', type=str, help='Transaction hash to process')
    
    args = parser.parse_args()
    
    process_transaction(args.tx_hash)
