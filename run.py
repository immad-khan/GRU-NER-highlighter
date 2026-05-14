import subprocess
import os
import sys

print("=" * 50)
print("  NER GRU Project - Auto Runner")
print("=" * 50)

os.chdir('backend')

# Step 1: Install requirements
print("\n📦 Installing requirements...")
subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])

# Step 2: Train model
print("\n🚀 Training model...")
subprocess.run([sys.executable, 'train.py'])

# Step 3: Start Flask server
print("\n🌐 Starting backend server...")
print("➡ Open frontend/index.html in your browser!")
subprocess.run([sys.executable, 'app.py'])