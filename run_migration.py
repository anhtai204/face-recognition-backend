#!/usr/bin/env python3
"""
Script to run database migration for face recognition system.
"""

import os
import sys
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

from alembic.config import Config
from alembic import command
from app.core.config import settings

def run_migration():
    """Run database migration."""
    print("🚀 Starting Face Recognition Database Migration")
    print("=" * 50)
    
    # Change to backend directory
    os.chdir(backend_dir)
    
    # Create alembic config
    alembic_cfg = Config("alembic.ini")
    
    # Set database URL
    alembic_cfg.set_main_option("sqlalchemy.url", str(settings.SQLALCHEMY_DATABASE_URI))
    
    try:
        print("🔄 Running database migration...")
        command.upgrade(alembic_cfg, "head")
        print("✅ Migration completed successfully!")
        print("🎉 Face recognition system is ready to use!")
        
        # Test database connection
        print("\n🔍 Testing database connection...")
        from app.core.db import engine
        from sqlmodel import text
        
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            version = result.fetchone()[0]
            print(f"✅ Connected to PostgreSQL: {version}")
            
            # Check if pgvector extension is available
            result = conn.execute(text("SELECT * FROM pg_extension WHERE extname = 'vector';"))
            if result.fetchone():
                print("✅ pgvector extension is installed")
            else:
                print("⚠️  pgvector extension not found - please install it manually")
                
    except Exception as e:
        print(f"❌ Migration failed: {e}")
        print("\n🔧 Troubleshooting steps:")
        print("1. Make sure PostgreSQL is running")
        print("2. Check database connection settings in config.py")
        print("3. Install pgvector extension: CREATE EXTENSION vector;")
        sys.exit(1)

if __name__ == "__main__":
    run_migration()
