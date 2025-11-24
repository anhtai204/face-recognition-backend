#!/usr/bin/env python3
"""
Script to run database migrations for the face recognition system.
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command: str, description: str) -> bool:
    """Run a command and return success status."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed")
        print(f"Error: {e.stderr}")
        return False

def main():
    """Main migration function."""
    print("🚀 Starting Face Recognition Database Migration")
    print("=" * 50)
    
    # Change to backend directory
    backend_dir = Path(__file__).parent.parent
    os.chdir(backend_dir)
    
    # Check if alembic is available
    if not run_command("python -c 'import alembic'", "Checking alembic availability"):
        print("❌ Alembic not found. Please install dependencies first:")
        print("   uv sync")
        sys.exit(1)
    
    # Run migration
    if not run_command("python -m alembic upgrade head", "Running database migration"):
        print("❌ Migration failed. Please check the error messages above.")
        sys.exit(1)
    
    print("=" * 50)
    print("✅ Database migration completed successfully!")
    print("🎉 Face recognition system is ready to use!")

if __name__ == "__main__":
    main()
