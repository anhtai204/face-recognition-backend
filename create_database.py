#!/usr/bin/env python3
"""
Script to create database schema for face recognition system.
"""

import os
import sys
from pathlib import Path

# Add the backend directory to Python path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

from sqlmodel import SQLModel, create_engine
from app.core.config import settings
from app.models import User, FaceEmbedding, AttendanceRecord

def create_database_schema():
    """Create database schema for face recognition system."""
    print("🚀 Creating Face Recognition Database Schema")
    print("=" * 50)
    
    try:
        # Create engine
        engine = create_engine(str(settings.SQLALCHEMY_DATABASE_URI))
        
        print("🔄 Creating database tables...")
        
        # Create all tables
        SQLModel.metadata.create_all(engine)
        
        print("✅ Database schema created successfully!")
        print("🎉 Face recognition system is ready to use!")
        
        # Test database connection
        print("\n🔍 Testing database connection...")
        from sqlmodel import text
        
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version();"))
            version = result.fetchone()[0]
            print(f"✅ Connected to PostgreSQL: {version}")
            
            # Check if tables were created
            result = conn.execute(text("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name IN ('users', 'faceembeddings', 'attendancerecords')
                ORDER BY table_name;
            """))
            tables = [row[0] for row in result.fetchall()]
            print(f"✅ Created tables: {', '.join(tables)}")
            
            # Check if pgvector extension is available
            try:
                result = conn.execute(text("SELECT * FROM pg_extension WHERE extname = 'vector';"))
                if result.fetchone():
                    print("✅ pgvector extension is installed")
                else:
                    print("⚠️  pgvector extension not found - please install it manually")
                    print("   Run: CREATE EXTENSION vector;")
            except Exception as e:
                print(f"⚠️  Could not check pgvector extension: {e}")
                print("   Please install pgvector extension manually")
                
    except Exception as e:
        print(f"❌ Database creation failed: {e}")
        print("\n🔧 Troubleshooting steps:")
        print("1. Make sure PostgreSQL is running")
        print("2. Check database connection settings in config.py")
        print("3. Create database: CREATE DATABASE facerecognition;")
        print("4. Install pgvector extension: CREATE EXTENSION vector;")
        sys.exit(1)

if __name__ == "__main__":
    create_database_schema()
