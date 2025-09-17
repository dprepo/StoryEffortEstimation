import pandas as pd
import numpy as np

def load_story_points_dataset(file_path=None):
    """Load story points dataset or create sample data"""
    if file_path and pd.io.common.file_exists(file_path):
        return pd.read_csv(file_path)
    
    # Sample dataset for demonstration
    data = {
        'story_id': range(1, 21),
        'description': [
            'User login functionality', 'Database migration script', 'API endpoint creation',
            'UI component design', 'Payment integration', 'Search functionality',
            'User profile management', 'Email notification system', 'Data validation',
            'Performance optimization', 'Security audit', 'Mobile responsiveness',
            'Third-party integration', 'Reporting dashboard', 'Cache implementation',
            'Error handling', 'Unit test coverage', 'Documentation update',
            'Code refactoring', 'Deployment automation'
        ],
        'actual_story_points': [3, 8, 5, 2, 13, 8, 5, 8, 3, 13, 21, 5, 13, 21, 8, 3, 5, 2, 8, 13]
    }
    return pd.DataFrame(data)

def preprocess_data(df):
    """Basic preprocessing for story point data"""
    df = df.dropna()
    df['description'] = df['description'].str.strip()
    return df