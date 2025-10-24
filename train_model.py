# train_model.py - Train Random Forest with selected features

import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

def train_final_model(csv_file):
    """
    Train Random Forest using features selected by Genetic Algorithm
    """
    print("\n" + "="*60)
    print("TRAINING FINAL RANDOM FOREST MODEL")
    print("="*60)
    
    # Load processed data
    print("\n1. Loading data...")
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    print(f"   Total samples: {len(df)}")
    
    # Load GA results (features selected by Genetic Algorithm)
    print("\n2. Loading best features from Genetic Algorithm...")
    try:
        with open('data/ga_results.pkl', 'rb') as f:
            ga_results = pickle.load(f)
        
        selected_features = ga_results['best_features']
        print(f"   Features selected by GA: {len(selected_features)}")
        for feat in selected_features:
            print(f"     ✓ {feat}")
    except FileNotFoundError:
        print("   ⚠ GA results not found! Using all features instead.")
        selected_features = [col for col in df.columns if col not in 
                           ['Open', 'High', 'Low', 'Close', 'Volume', 
                            'Dividends', 'Stock Splits', 'Target']]
    
    # Prepare data
    print("\n3. Preparing training data...")
    X = df[selected_features].values
    y = df['Target'].values
    
    # Split: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Testing samples: {len(X_test)}")
    print(f"   UP days in training: {sum(y_train)} ({sum(y_train)/len(y_train)*100:.1f}%)")
    print(f"   DOWN days in training: {len(y_train)-sum(y_train)} ({(len(y_train)-sum(y_train))/len(y_train)*100:.1f}%)")
    
    # Train Random Forest
    print("\n4. Training Random Forest Classifier...")
    print("   Parameters:")
    print("     - Number of trees: 100")
    print("     - Max depth: 10")
    print("     - Min samples split: 5")
    
    model = RandomForestClassifier(
        n_estimators=100,      # Number of trees
        max_depth=10,          # Maximum tree depth
        min_samples_split=5,   # Minimum samples to split a node
        random_state=42
    )
    
    model.fit(X_train, y_train)
    print("   ✓ Model trained successfully!")
    
    # Make predictions
    print("\n5. Making predictions...")
    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)
    
    # Calculate metrics
    print("\n6. Evaluating model performance...")
    print("\n   --- TRAINING SET RESULTS ---")
    train_accuracy = accuracy_score(y_train, train_predictions)
    train_precision = precision_score(y_train, train_predictions)
    train_recall = recall_score(y_train, train_predictions)
    train_f1 = f1_score(y_train, train_predictions)
    
    print(f"   Accuracy:  {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"   Precision: {train_precision:.4f} ({train_precision*100:.2f}%)")
    print(f"   Recall:    {train_recall:.4f} ({train_recall*100:.2f}%)")
    print(f"   F1-Score:  {train_f1:.4f}")
    
    print("\n   --- TESTING SET RESULTS ---")
    test_accuracy = accuracy_score(y_test, test_predictions)
    test_precision = precision_score(y_test, test_predictions)
    test_recall = recall_score(y_test, test_predictions)
    test_f1 = f1_score(y_test, test_predictions)
    
    print(f"   Accuracy:  {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"   Precision: {test_precision:.4f} ({test_precision*100:.2f}%)")
    print(f"   Recall:    {test_recall:.4f} ({test_recall*100:.2f}%)")
    print(f"   F1-Score:  {test_f1:.4f}")
    
    # Confusion Matrix
    print("\n   --- CONFUSION MATRIX (Test Set) ---")
    cm = confusion_matrix(y_test, test_predictions)
    print(f"   True Negatives (DOWN predicted as DOWN):  {cm[0][0]}")
    print(f"   False Positives (DOWN predicted as UP):   {cm[0][1]}")
    print(f"   False Negatives (UP predicted as DOWN):   {cm[1][0]}")
    print(f"   True Positives (UP predicted as UP):      {cm[1][1]}")
    
    # Feature Importance
    print("\n7. Feature Importance (what matters most?)...")
    feature_importance = model.feature_importances_
    importance_df = pd.DataFrame({
        'Feature': selected_features,
        'Importance': feature_importance
    }).sort_values('Importance', ascending=False)
    
    print("\n   Top features by importance:")
    for idx, row in importance_df.iterrows():
        bar = "█" * int(row['Importance'] * 50)
        print(f"   {row['Feature']:20s} {bar} {row['Importance']:.4f}")
    
    # Save the model
    print("\n8. Saving model...")
    model_data = {
        'model': model,
        'selected_features': selected_features,
        'feature_importance': importance_df,
        'test_accuracy': test_accuracy,
        'train_accuracy': train_accuracy,
        'metrics': {
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1
        }
    }
    
    with open('models/random_forest_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("   ✓ Model saved to: models/random_forest_model.pkl")
    
    # Create simple visualization
    print("\n9. Creating visualization...")
    create_simple_plot(test_accuracy, train_accuracy, importance_df)
    
    print("\n" + "="*60)
    print("MODEL TRAINING COMPLETE!")
    print("="*60)
    print(f"\n✓ Final Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"✓ Model ready for predictions!")
    print(f"✓ Files saved in 'models/' folder")
    
    return model, selected_features, test_accuracy


def create_simple_plot(test_acc, train_acc, importance_df):
    """
    Create a simple bar chart showing accuracy and feature importance
    """
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Plot 1: Accuracy comparison
        ax1.bar(['Training', 'Testing'], [train_acc*100, test_acc*100], 
                color=['#4CAF50', '#2196F3'])
        ax1.set_ylabel('Accuracy (%)')
        ax1.set_title('Model Accuracy')
        ax1.set_ylim([0, 100])
        for i, v in enumerate([train_acc*100, test_acc*100]):
            ax1.text(i, v + 2, f'{v:.1f}%', ha='center', fontweight='bold')
        
        # Plot 2: Feature importance (top 5)
        top_5 = importance_df.head(5)
        ax2.barh(top_5['Feature'], top_5['Importance'], color='#FF9800')
        ax2.set_xlabel('Importance')
        ax2.set_title('Top 5 Important Features')
        
        plt.tight_layout()
        plt.savefig('models/model_results.png', dpi=100, bbox_inches='tight')
        print("   ✓ Visualization saved to: models/model_results.png")
        plt.close()
    except Exception as e:
        print(f"   ⚠ Could not create plot: {e}")


def test_prediction_example():
    """
    Show example of how to use the trained model
    """
    print("\n" + "="*60)
    print("EXAMPLE: HOW TO MAKE PREDICTIONS")
    print("="*60)
    
    # Load model
    with open('models/random_forest_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']
    features = model_data['selected_features']
    
    # Load some test data
    df = pd.read_csv('data/AAPL_data_with_features.csv', index_col=0, parse_dates=True)
    
    # Get last 5 days
    last_5_days = df[features].tail(5)
    
    print(f"\nPredicting last 5 days of data:")
    print(f"Features used: {', '.join(features)}\n")
    
    for idx, (date, row) in enumerate(last_5_days.iterrows(), 1):
        X_sample = row.values.reshape(1, -1)
        prediction = model.predict(X_sample)[0]
        probability = model.predict_proba(X_sample)[0]
        
        result = "UP ⬆" if prediction == 1 else "DOWN ⬇"
        confidence = probability[prediction] * 100
        
        print(f"{idx}. Date: {date.strftime('%Y-%m-%d')}")
        print(f"   Prediction: {result}")
        print(f"   Confidence: {confidence:.1f}%\n")


# Run training
if __name__ == "__main__":
    # Create models folder if it doesn't exist
    import os
    os.makedirs('models', exist_ok=True)
    
    # Train the model
    model, features, accuracy = train_final_model('data/AAPL_data_with_features.csv')
    
    # Show example predictions
    test_prediction_example()
    
    print("\n" + "="*60)
    print("NEXT STEP: Build the Flask web application!")
    print("="*60)