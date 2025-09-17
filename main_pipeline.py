from data_loader import load_story_points_dataset, preprocess_data
from geval_framework import GEvalFramework
from baseline_estimator import BaselineEstimator
from sklearn.model_selection import train_test_split
import pandas as pd

def run_evaluation_pipeline():
    """Main pipeline for story point estimation evaluation"""
    
    # 1. Data preprocessing
    print("Loading and preprocessing data...")
    df = load_story_points_dataset()
    df = preprocess_data(df)
    
    # Split data
    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)
    
    # 2. Train baseline estimator
    print("Training baseline estimator...")
    estimator = BaselineEstimator()
    estimator.fit(train_df['description'], train_df['actual_story_points'])
    
    # 3. Generate predictions
    print("Generating predictions...")
    predictions = estimator.predict(test_df['description'])
    
    # 4. Evaluate with baseline metrics
    print("Calculating baseline metrics...")
    baseline_metrics = estimator.evaluate_metrics(
        test_df['actual_story_points'].values, 
        predictions
    )
    
    # 5. G-Eval evaluation
    print("Running G-Eval evaluation...")
    geval = GEvalFramework()
    geval_results = geval.evaluate_batch(
        test_df['description'].tolist(),
        predictions.tolist(),
        test_df['actual_story_points'].tolist()
    )
    
    # 6. Results summary
    results = {
        'baseline_metrics': baseline_metrics,
        'geval_scores': geval_results,
        'test_predictions': pd.DataFrame({
            'description': test_df['description'].values,
            'actual': test_df['actual_story_points'].values,
            'predicted': predictions,
            'geval_score': geval_results['individual_scores']
        })
    }
    
    print("\n=== EVALUATION RESULTS ===")
    print(f"Baseline MAE: {baseline_metrics['MAE']:.2f}")
    print(f"Baseline MAPE: {baseline_metrics['MAPE']:.2f}%")
    print(f"G-Eval Mean Score: {geval_results['mean_score']:.2f}/5")
    
    return results

if __name__ == "__main__":
    results = run_evaluation_pipeline()