from vectordb import ChromaStore
import numpy as np

store = ChromaStore()
store.create_collection()
emb = np.random.randn(512)
ids = ['img_1', 'img_1']
meta = [{'modality':'image','content':'Taj Mahal photo'},{'modality':'image','content':'Taj Mahal photo'}]

ok = store.add_embeddings([emb, emb], ids, meta)
print('add_embeddings returned:', ok)
print('store stats:', store.get_collection_stats())
print('stored ids:', getattr(store, '_ids', None))
print('stored metadatas:', getattr(store, '_metadatas', None))
