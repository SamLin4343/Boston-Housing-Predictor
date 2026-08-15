"""
Real Estate Price Prediction Project
Predicts housing prices using Linear Regression and Random Forest models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class HousingPricePredictor:
    """Predict housing prices using machine learning models."""
    
    def __init__(self, csv_path, target_col='MEDV'):
        """
        Initialize the predictor with data.
        
        Args:
            csv_path: Path to the housing data CSV file
            target_col: Name of the target column (price)
        """
        self.csv_path = csv_path
        self.target_col = target_col
        self.df = None
        self.df_clean = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_cols = None
        self.lr_model = None
        self.rf_model = None
        self.results = {}
    
    def load_data(self):
        """Load data from CSV file."""
        self.df = pd.read_csv(self.csv_path)
        return self.df
    
    def explore_data(self):
        """Return data exploration statistics."""
        return {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'description': self.df.describe().to_dict(),
            'correlations': self.df.corr()[self.target_col].sort_values(ascending=False).to_dict()
        }
    
    def visualize_correlations(self):
        """Plot correlation heatmap."""
        plt.figure(figsize=(10, 8))
        correlation_matrix = self.df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    def visualize_target_distribution(self):
        """Plot distribution of target variable."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].hist(self.df[self.target_col], bins=30, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel(self.target_col)
        axes[0].set_ylabel('Frequency')
        axes[0].set_title(f'Distribution of {self.target_col}')
        
        axes[1].boxplot(self.df[self.target_col])
        axes[1].set_ylabel(self.target_col)
        axes[1].set_title(f'Box Plot of {self.target_col}')
        
        plt.tight_layout()
        plt.show()
    
    def clean_data(self):
        """Clean and prepare data for modeling."""
        self.df_clean = self.df.copy()
        
        # Drop rows with missing target
        self.df_clean = self.df_clean.dropna(subset=[self.target_col])
        
        # Fill missing values with median
        for col in self.df_clean.columns:
            if self.df_clean[col].isnull().sum() > 0:
                self.df_clean[col].fillna(self.df_clean[col].median(), inplace=True)
        
        return self.df_clean
    
    def prepare_features(self):
        """Prepare features for modeling."""
        self.feature_cols = [col for col in self.df_clean.columns if col != self.target_col]
        X = self.df_clean[self.feature_cols]
        y = self.df_clean[self.target_col]
        return X, y
    
    def split_data(self, test_size=0.3, random_state=42):
        """Split data into train and test sets."""
        X, y = self.prepare_features()
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def train_linear_regression(self):
        """Train Linear Regression model."""
        self.lr_model = LinearRegression()
        self.lr_model.fit(self.X_train, self.y_train)
        
        y_pred_train = self.lr_model.predict(self.X_train)
        y_pred_test = self.lr_model.predict(self.X_test)
        
        lr_results = {
            'model': self.lr_model,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'r2_train': r2_score(self.y_train, y_pred_train),
            'r2_test': r2_score(self.y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            'mae': mean_absolute_error(self.y_test, y_pred_test)
        }
        
        self.results['linear_regression'] = lr_results
        return lr_results
    
    def train_random_forest(self, n_estimators=100):
        """Train Random Forest model."""
        self.rf_model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        self.rf_model.fit(self.X_train, self.y_train)
        
        y_pred_train = self.rf_model.predict(self.X_train)
        y_pred_test = self.rf_model.predict(self.X_test)
        
        rf_results = {
            'model': self.rf_model,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'r2_train': r2_score(self.y_train, y_pred_train),
            'r2_test': r2_score(self.y_test, y_pred_test),
            'rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            'mae': mean_absolute_error(self.y_test, y_pred_test)
        }
        
        self.results['random_forest'] = rf_results
        return rf_results
    
    def get_feature_importance(self, model_type='random_forest'):
        """Get feature importance scores."""
        if model_type == 'random_forest':
            importance_df = pd.DataFrame({
                'Feature': self.feature_cols,
                'Importance': self.rf_model.feature_importances_
            }).sort_values('Importance', ascending=False)
        elif model_type == 'linear_regression':
            importance_df = pd.DataFrame({
                'Feature': self.feature_cols,
                'Coefficient': self.lr_model.coef_
            }).sort_values('Coefficient', ascending=False, key=abs)
        
        return importance_df
    
    def cross_validate(self, cv=5):
        """Perform cross-validation on both models."""
        cv_results = {
            'linear_regression': cross_val_score(
                self.lr_model, self.X_train, self.y_train, cv=cv, scoring='r2'
            ),
            'random_forest': cross_val_score(
                self.rf_model, self.X_train, self.y_train, cv=cv, scoring='r2'
            )
        }
        return cv_results
    
    def visualize_predictions(self):
        """Plot actual vs predicted values."""
        lr_results = self.results['linear_regression']
        rf_results = self.results['random_forest']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].scatter(self.y_test, lr_results['y_pred_test'], alpha=0.5, s=20)
        axes[0].plot([self.y_test.min(), self.y_test.max()], 
                     [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel('Actual Price')
        axes[0].set_ylabel('Predicted Price')
        axes[0].set_title(f'Linear Regression (R²={lr_results["r2_test"]:.4f})')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].scatter(self.y_test, rf_results['y_pred_test'], alpha=0.5, s=20, color='green')
        axes[1].plot([self.y_test.min(), self.y_test.max()], 
                     [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[1].set_xlabel('Actual Price')
        axes[1].set_ylabel('Predicted Price')
        axes[1].set_title(f'Random Forest (R²={rf_results["r2_test"]:.4f})')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_residuals(self):
        """Plot residuals for both models."""
        lr_results = self.results['linear_regression']
        rf_results = self.results['random_forest']
        
        residuals_lr = self.y_test - lr_results['y_pred_test']
        residuals_rf = self.y_test - rf_results['y_pred_test']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].scatter(lr_results['y_pred_test'], residuals_lr, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted Price')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Linear Regression - Residual Plot')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].scatter(rf_results['y_pred_test'], residuals_rf, alpha=0.5, color='green')
        axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Predicted Price')
        axes[1].set_ylabel('Residuals')
        axes[1].set_title('Random Forest - Residual Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def visualize_feature_importance(self, top_n=10):
        """Plot top N important features."""
        importance_df = self.get_feature_importance('random_forest')
        top_features = importance_df.head(top_n)
        
        plt.figure(figsize=(10, 6))
        plt.barh(top_features['Feature'], top_features['Importance'], alpha=0.7, color='steelblue')
        plt.xlabel('Importance Score')
        plt.title(f'Top {top_n} Most Important Features (Random Forest)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.show()
    
    def get_summary(self):
        """Return summary statistics."""
        lr_results = self.results['linear_regression']
        rf_results = self.results['random_forest']
        
        summary = {
            'dataset': {
                'total_samples': len(self.df_clean),
                'features': len(self.feature_cols),
                'target_column': self.target_col,
                'price_range': {'min': self.y_train.min(), 'max': self.y_train.max()}
            },
            'linear_regression': {
                'r2_test': lr_results['r2_test'],
                'rmse': lr_results['rmse'],
                'mae': lr_results['mae']
            },
            'random_forest': {
                'r2_test': rf_results['r2_test'],
                'rmse': rf_results['rmse'],
                'mae': rf_results['mae']
            },
            'best_model': 'random_forest' if rf_results['r2_test'] > lr_results['r2_test'] else 'linear_regression'
        }
        
        return summary


def main():
    """Main pipeline."""
    predictor = HousingPricePredictor(
        csv_path='~/Desktop/Boston Housing/housing.csv',
        target_col='MEDV'
    )
    
    # Load and explore
    predictor.load_data()
    predictor.clean_data()
    predictor.split_data()
    
    # Train models
    predictor.train_linear_regression()
    predictor.train_random_forest()
    
    # Visualize
    predictor.visualize_predictions()
    predictor.visualize_residuals()
    predictor.visualize_feature_importance()
    
    # Get results
    summary = predictor.get_summary()
    feature_importance = predictor.get_feature_importance()
    
    return predictor, summary, feature_importance


if __name__ == '__main__':
    predictor, summary, importance = main()