"""
Supabase Client Module
Handles Supabase database connection and configuration
"""

import os
from dotenv import load_dotenv
from typing import Optional

# Load environment variables
load_dotenv()


def is_supabase_configured() -> bool:
    """Check if Supabase environment variables are configured"""
    url = os.environ.get('SUPABASE_URL')
    key = os.environ.get('SUPABASE_ANON_KEY')
    # Check if they're not placeholder values
    return bool(url and key and url != 'https://placeholder.supabase.co' and key != 'placeholder-key')


def get_supabase_client():
    """Get Supabase client instance, returns None if not configured"""
    if not is_supabase_configured():
        return None
    
    try:
        from supabase import create_client, Client
        supabase_url = os.environ.get('SUPABASE_URL')
        supabase_key = os.environ.get('SUPABASE_ANON_KEY')
        return create_client(supabase_url, supabase_key)
    except Exception as e:
        print(f'Warning: Could not initialize Supabase client: {e}')
        return None
