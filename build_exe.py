import os
import subprocess
import sys

def build():
    print("Starting build process using PyInstaller...")
    
    # Define paths
    python_exe = os.path.join(".venv", "Scripts", "python.exe")
    pyinstaller_exe = os.path.join(".venv", "Scripts", "pyinstaller.exe")
    
    if not os.path.exists(pyinstaller_exe):
        print("Error: PyInstaller not found in the virtual environment.")
        print("Please ensure you have run pip install.")
        sys.exit(1)
        
    # Build command
    cmd = [
        pyinstaller_exe,
        "--noconfirm",
        "--onefile",              # Bundle everything into a single executable
        "--windowed",              # Prevent command prompt window from showing
        "--name=AI_Watermark_Remover",
        "--collect-all=customtkinter",   # Package customtkinter assets
        "--collect-all=imageio_ffmpeg",  # Package imageio-ffmpeg binaries
        "app.py"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    
    try:
        subprocess.run(cmd, check=True)
        print("\n==================================================")
        print("SUCCESS: Standalone executable built successfully!")
        print("You can find the executable in the 'dist' folder:")
        print(f"Path: {os.path.abspath(os.path.join('dist', 'AI_Watermark_Remover.exe'))}")
        print("==================================================")
    except subprocess.CalledProcessError as e:
        print(f"\nError: PyInstaller build failed with exit code {e.returncode}")
        sys.exit(e.returncode)

if __name__ == "__main__":
    build()
