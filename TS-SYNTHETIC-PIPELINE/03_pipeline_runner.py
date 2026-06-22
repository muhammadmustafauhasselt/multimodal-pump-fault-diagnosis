import os

print("RUNNING STEP 1...")
os.system("python 01_generate_timeseries.py")

print("STEP 1 DONE")

print("RUNNING STEP 2...")
os.system("python 02_qwen_api_generator.py")

print("STEP 2 DONE")

print("ALL DONE 🚀")
