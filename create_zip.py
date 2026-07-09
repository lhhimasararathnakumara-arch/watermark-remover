import os
import zipfile

def zip_project(output_filename):
    # Directories and files to exclude
    exclude_dirs = {'.venv', '__pycache__', '.git', '.idea', 'build', 'dist', 'uploads'}
    exclude_files = {'create_zip.py', output_filename}

    print(f"Creating {output_filename}...")
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk('.'):
            # Modify dirs in-place to exclude unwanted directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            
            for file in files:
                if file in exclude_files or file.endswith('.pyc'):
                    continue
                file_path = os.path.join(root, file)
                # Calculate the relative path to store inside the ZIP
                arcname = os.path.relpath(file_path, '.')
                print(f"Adding {arcname}")
                zipf.write(file_path, arcname)

    print(f"\nSuccessfully created {output_filename}")

if __name__ == "__main__":
    zip_project("WatermarkRemover_Project.zip")
