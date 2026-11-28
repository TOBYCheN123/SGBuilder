import csv
import os

from BlockchainSpider.items import AccountTransferItem
from BlockchainSpider.items.subgraph import RankItem, UTXOTransferItem
from BlockchainSpider.pipelines.sync import unpacked_sync_item


class TransferDeduplicatePipeline:
    def __init__(self):
        self.vis = set()

    @unpacked_sync_item
    def process_item(self, item, spider):
        # deduplicate account transfers
        if isinstance(item, AccountTransferItem):
            if item['id'] in self.vis:
                return None
            self.vis.add(item['id'])

        # deduplicate UTXO transfers
        elif isinstance(item, UTXOTransferItem):
            if item['id'] in self.vis:
                return None
            self.vis.add(item['id'])

        return item


# class AccountTransfer2csvPipeline:
#     def __init__(self):
#         self.out_dir = './data'
#         self.file = None
#         self.file_mode = 'w'
#         self.writer = None
#         self.item_type = AccountTransferItem
#         self.fields = list(AccountTransferItem.fields.keys())
#         if 'id' in self.fields:
#             self.fields.remove('id')

#     def open_spider(self, spider):
#         self.out_dir = spider.__dict__.get('out', self.out_dir)
#         if not os.path.exists(self.out_dir):
#             os.makedirs(self.out_dir)
#         self.file_mode = spider.__dict__.get('out_mode', self.file_mode)
#         fn = '%s.csv' % self.item_type.__name__
#         path = os.path.join(self.out_dir, fn)

#         # process output fields
#         fields = spider.__dict__.get('out_fields', None)
#         if fields is not None:
#             fields = fields.split(',')
#             self.fields = fields
#         self.fields.sort()

#         # init the output file
#         has_old_file = os.path.exists(path)
#         self.file = open(path, self.file_mode, encoding='utf-8', newline='\n')
#         self.writer = csv.writer(self.file)
#         if self.file_mode == 'a' and has_old_file:
#             return
#         self.writer.writerow(self.fields)

#     @unpacked_sync_item
#     def process_item(self, item, spider):
#         if self.out_dir is None or not isinstance(item, self.item_type):
#             return item
#         row_data = list()
#         for field in self.fields:
#             value = item.get(field)
#             if value is not None:
#                 row_data.append(value)
#                 continue
#             kwargs = item.get_context_kwargs()
#             value = kwargs.get(field, '')
#             row_data.append(value)
#         self.writer.writerow(row_data)
#         return item

#     def close_spider(self, spider):
#         self.file.close()

class AccountTransfer2csvPipeline:
    def __init__(self):
        self.out_dir = './data'
        self.file = None
        self.file_mode = 'w'
        self.writer = None
        self.item_type = AccountTransferItem

    def open_spider(self, spider):
        # 获取source参数作为seed地址哈希
        self.seed_hash = spider.__dict__.get('source', 'default')
        # self.out_dir = os.path.join('./data', self.seed_hash)  # 主目录为seed地址哈希
        base_dir = spider.__dict__.get('out', './data')  # 使用out参数，如果没提供则默认为'./data'
        self.out_dir = os.path.join(base_dir, self.seed_hash)  # 主目录为seed地址哈希
        
        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)
        
        self.file_mode = spider.__dict__.get('out_mode', self.file_mode)
        fn = '%s.csv' % self.seed_hash
        path = os.path.join(self.out_dir, fn)

        # 获取所有字段并重新排序：前四个固定为hash, from, to, value，其余按原顺序
        all_fields = list(AccountTransferItem.fields.keys())
        if 'id' in all_fields:
            all_fields.remove('id')
        
        # 确保前四个字段是固定的顺序
        fixed_order = ['hash', 'address_from', 'address_to', 'value']
        remaining_fields = [f for f in all_fields if f not in fixed_order]
        self.fields = fixed_order + remaining_fields
        
        # 创建列名映射：address_from -> from, address_to -> to
        self.field_names = ['hash', 'from', 'to', 'value']
        for f in remaining_fields:
            self.field_names.append(f)

        # init the output file
        has_old_file = os.path.exists(path)
        self.file = open(path, self.file_mode, encoding='utf-8', newline='\n')
        self.writer = csv.writer(self.file)
        if self.file_mode == 'a' and has_old_file:
            return
        self.writer.writerow(self.field_names)  # 按要求的顺序设置列名

    @unpacked_sync_item
    def process_item(self, item, spider):
        if hasattr(self, 'seed_hash') and not isinstance(item, self.item_type):
            return item
        if not hasattr(self, 'seed_hash'):  # 如果没有初始化seed_hash，跳过处理
            return item
            
        row_data = list()
        # 按照预设的字段顺序读取数据
        for field in self.fields:
            value = item.get(field)
            if value is not None:
                row_data.append(value)
                continue
            kwargs = item.get_context_kwargs()
            value = kwargs.get(field, '')
            row_data.append(value)
        self.writer.writerow(row_data)
        return item

    def close_spider(self, spider):
        if hasattr(self, 'file'):
            self.file.close()


class UTXOTransfer2csvPipeline(AccountTransfer2csvPipeline):
    def __init__(self):
        super().__init__()
        self.item_type = UTXOTransferItem
        self.fields = list(UTXOTransferItem.fields.keys())
        if 'id' in self.fields:
            self.fields.remove('id')


# class Rank2csvPipeline:
#     def __init__(self):
#         self.out_dir = './data'
#         self.latest_item = None

#     def open_spider(self, spider):
#         self.out_dir = spider.__dict__.get('out', self.out_dir)
#         if not os.path.exists(self.out_dir):
#             os.makedirs(self.out_dir)

#     @unpacked_sync_item
#     def process_item(self, item, spider):
#         if self.out_dir is None or not isinstance(item, RankItem):
#             return item
#         data = item['data']
#         ranks = list(data.items())
#         ranks.sort(key=lambda x: x[1], reverse=True)
#         path = os.path.join(
#             self.out_dir,
#             '%s.csv' % RankItem.__name__,
#         )
#         with open(path, 'w', encoding='utf-8', newline='\n') as f:
#             w = csv.writer(f)
#             w.writerow(['address', 'rank'])
#             for addr, val in ranks:
#                 w.writerow([addr, val])
#         return item

class Rank2csvPipeline:
    def __init__(self):
        self.out_dir = './data'
        self.latest_item = None

    def open_spider(self, spider):
        # 获取source参数作为seed地址哈希
        self.seed_hash = spider.__dict__.get('source', 'default')
        # 在importance子目录下创建文件
        # self.out_dir = os.path.join('./data', self.seed_hash, 'importance')
        base_dir = spider.__dict__.get('out', './data')  # 使用out参数，如果没提供则默认为'./data'
        self.out_dir = os.path.join(base_dir, self.seed_hash, 'importance')  # 主目录为seed地址哈希
        
        if not os.path.exists(self.out_dir):
            os.makedirs(self.out_dir)

    @unpacked_sync_item
    def process_item(self, item, spider):
        if hasattr(self, 'seed_hash') and not isinstance(item, RankItem):
            return item
        if not hasattr(self, 'seed_hash'):  # 如果没有初始化seed_hash，跳过处理
            return item
            
        data = item['data']
        ranks = list(data.items())
        ranks.sort(key=lambda x: x[1], reverse=True)
        path = os.path.join(
            self.out_dir,
            '%s.csv' % self.seed_hash,  # 使用seed地址哈希命名
        )
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            w = csv.writer(f)
            w.writerow(['node', 'importance_score'])  # 修改列名为要求的名称
            for addr, val in ranks:
                w.writerow([addr, val])
        return item