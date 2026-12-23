# ==============================================================================
# Project     : walmart-sales-analysis
# File        : src/__init__.py
# Author      : Md Tariqul Islam | Northeastern University
# Affiliation : SCIRED | Ada Forsyth Institute | University of Western Florida |
#               University of Arkansas for Medical Sciences
# ==============================================================================

"""
Walmart Sales Analysis Package

A comprehensive data analytics and forecasting pipeline for Walmart store sales.
"""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

from .data_loader import load_walmart_data, validate_data
from .preprocessing import clean_data, feature_engineering, prepare_modeling_data
from .modeling import SalesForecaster, create_time_series_features
from .visualization import (plot_sales_trends, plot_correlation_heatmap,
                          plot_feature_importance, create_interactive_sales_plot,
                          save_plot)

__all__ = [
    # Data loading
    "load_walmart_data",
    "validate_data",
    
    # Preprocessing
    "clean_data", 
    "feature_engineering",
    "prepare_modeling_data",
    
    # Modeling
    "SalesForecaster",
    "create_time_series_features",
    
    # Visualization
    "plot_sales_trends",
    "plot_correlation_heatmap", 
    "plot_feature_importance",
    "create_interactive_sales_plot",
    "save_plot",
]

