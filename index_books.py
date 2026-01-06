#!/usr/bin/env python3
"""
Script to run the book indexing from the project root
"""

import sys
import os

# Add the project root and api directory to the Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'api'))

# Load environment variables
from dotenv import load_dotenv
load_dotenv('.env.local')

# Import required modules from the api directory
import api.book_indexer
import api.vector_db

def main():
    print("Starting book indexing...")

    # Access the book indexer instance
    book_indexer_instance = api.book_indexer.book_indexer

    # Run the indexing
    result = book_indexer_instance.index_books(docs_path="docs")
    print("Indexing completed:", result)

    # Check the status
    status = book_indexer_instance.check_index_status()
    print("Index status:", status)

if __name__ == "__main__":
    main()