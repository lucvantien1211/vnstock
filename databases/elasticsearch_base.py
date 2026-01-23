from elasticsearch import Elasticsearch, helpers
from dotenv import load_dotenv
import os
import json
load_dotenv()

chunk_size = 1000
class client:
    def __init__(self):
        self.hosts = json.loads(os.getenv("hosts", "[]"))
        # self.port = port if port else cfgs.port
        # self.username = username
        # self.password = password
        self.client = None
        try:
            if not self.client:
                self.client = Elasticsearch(self.hosts, scheme="http", timeout=300)
                self.client._headers = {"Content-Type": "application/json"}

            if self.client.ping():
                print("-------------- Connected to Elasticsearch --------------")
            else:
                print("!!!!!!!!!!!!!!!!!!!!!!! Could not connect to Elasticsearch !!!!!!!!!!!!!!!!!!!!!!!")
        except Exception as e:
            print('Sorry, problem trying to create Elasticsearch client.')
            print(str(e))

    def search(self, index, body):
        return self.client.search(index=index, body=body)

    def get(self, index, id):
        return self.client.get(index=index, id=id)

    #* create index
    # settings example:
    # settings = {
    #   "mappings": {
    #     "properties": {
    #       "age":    { "type": "integer" },
    #       "email":  { "type": "keyword"  },
    #       "name":   { "type": "text"  }
    #     }
    #   }
    # }*#
    def create_index(self, index, settings):
        created = False
        try:
            if not self.client.indices.exists(index):
                # Ignore 400 means to ignore "Index Already Exist" error.
                self.client.indices.create(index=index, ignore=400, body=settings)
            created = True
        except Exception as ex:
            print(f'Something went wrong and I could not create index.. {index}')
            print(str(ex))
        finally:
            return created

    # insert one object
    def insert(self, index, data):
        result = False
        try:
            self.client.index(index=index, body=data)
            result = True
        except Exception as e:
            print(f'Something went wrong and I could not index.. {str(data)}')
            print(str(e))
        finally:
            return result

    # insert with bulk - array object
    def inserts(self, index, data):
        inserted = False
        try:
            helpers.bulk(self.client, data, index=index, chunk_size=chunk_size)
            inserted = True
        except Exception as e:
            print(f'Something went wrong and I could not bulk.. {index}')
            print(str(e))
        finally:
            return inserted

    def update(self, index, id, data):
        updated = False
        try:
            self.client.update(index=index, id=id, body={"doc": data})
            updated = True
        except Exception as e:
            print(f'Something went wrong and I could not update.. {index}')
            print(str(e))
        finally:
            return updated

    def delete(self, index, id):
        deleted = False
        try:
            self.client.delete(index=index, id=id)
            deleted = True
        except Exception as e:
            print(f'Something went wrong and I could not delete.. {index}')
            print(str(e))
        finally:
            return deleted



