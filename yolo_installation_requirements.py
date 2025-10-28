# -*- coding: utf-8 -*-
"""
Created on Fri Aug 29 12:03:32 2025

@author: ArVrStudent
"""

# 00_install_requirements.py
import subprocess, sys

pkgs = [
    "ultralytics>=8.2.0",
    "opencv-python",
    "Pillow",
    "PyYAML",
    "tqdm",
]
subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet"] + pkgs)

print("\nInstalled:")
for p in pkgs:
    print(" -", p)
print("\nDone.")
