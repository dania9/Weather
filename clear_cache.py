import shutil
import os

cache_path = os.path.expanduser(r'~\AppData\Local\Meteostat\cache')
if os.path.exists(cache_path):
    shutil.rmtree(cache_path)
    print("Meteostat cache cleared successfully.")
else:
    print("No Meteostat cache found. It will be created at next data fetch.")