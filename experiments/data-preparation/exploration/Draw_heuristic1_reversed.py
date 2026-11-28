import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import matplotlib.ticker as ticker
from matplotlib import gridspec

# Configuration settings
sns.set(style="whitegrid")
# plt.rcParams['font.family'] = 'DejaVu Sans'  # Using default sans-serif font
plt.rcParams['axes.unicode_minus'] = False

# Load data
def load_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Convert to DataFrame
    rows = []
    for gang, values in data.items():
        rows.append({
            'gang_id': gang,
            'total_nodes': values[0],
            'funded_nodes': values[1],
            'funded_ratio': values[2]
        })
    
    df = pd.DataFrame(rows)
    
    # Extract gang number for sorting
    df['gang_num'] = df['gang_id'].str.extract(r'Top(\d+)').astype(int)
    df = df.sort_values('gang_num').reset_index(drop=True)
    
    return df

# 1. Ratio distribution plot
def plot_ratio_distribution(df):
    plt.figure(figsize=(14, 8))
    
    # Calculate overall average
    overall_ratio = df['funded_ratio'].mean()
    
    # Create bar plot
    ax = sns.barplot(x='gang_id', y='funded_ratio', data=df, palette='viridis')
    
    # Add overall average line
    plt.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    plt.text(len(df)-1, overall_ratio+0.01, f'Overall average: {overall_ratio:.3f}', 
             fontsize=12, color='red', ha='right')
    
    # Set labels and title
    plt.title('Funded/Created Node Ratio in Top100 Phishing Gangs', fontsize=16)
    plt.xlabel('Gang ID', fontsize=12)
    plt.ylabel('Funded/Created Ratio', fontsize=12)
    
    # Rotate x-axis labels
    plt.xticks([])
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig('funded_ratio_distribution.png', dpi=300)
    plt.close()

# 2. Ratio vs Gang Size plot
def plot_ratio_vs_size(df):
    plt.figure(figsize=(14, 8))
    
    # Calculate overall average
    overall_ratio = df['funded_ratio'].mean()
    
    # Create scatter plot
    ax = sns.scatterplot(x='total_nodes', y='funded_ratio', data=df, 
                         size='total_nodes', sizes=(50, 500),
                         hue='total_nodes', palette='viridis',
                         alpha=0.8)
    
    # Add overall average line
    plt.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    plt.text(df['total_nodes'].max()*0.95, overall_ratio+0.01, 
             f'Overall average: {overall_ratio:.3f}', fontsize=12, color='red', ha='right')
    
    # Set log scale
    plt.xscale('log')
    
    # Set labels and title
    plt.title('Relationship Between Gang Size and Funded/Created Ratio', fontsize=16)
    plt.xlabel('Gang Size (log scale)', fontsize=12)
    plt.ylabel('Funded/Created Ratio', fontsize=12)
    
    # Add legend
    plt.legend(title='Gang Size', loc='best')
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig('ratio_vs_size.png', dpi=300)
    plt.close()

# 3. Ratio distribution boxplot
def plot_ratio_boxplot(df):
    plt.figure(figsize=(10, 8))
    
    # Create boxplot
    sns.boxplot(y='funded_ratio', data=df, color='skyblue')
    
    # Add overall average line
    overall_ratio = df['funded_ratio'].mean()
    plt.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    plt.text(0.5, overall_ratio+0.01, f'Overall average: {overall_ratio:.3f}', 
             fontsize=12, color='red', ha='center')
    
    # Set labels and title
    plt.title('Distribution of Funded/Created Ratios', fontsize=16)
    plt.ylabel('Funded/Created Ratio', fontsize=12)
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig('ratio_boxplot.png', dpi=300)
    plt.close()

# 4. Comprehensive dashboard
def plot_dashboard(df):
    # Create figure
    fig = plt.figure(figsize=(18, 12))
    gs = gridspec.GridSpec(2, 2, width_ratios=[3, 1], height_ratios=[1, 1])
    
    # Calculate overall average
    overall_ratio = df['funded_ratio'].mean()
    
    # Plot 1: Ratio distribution bar plot
    ax1 = plt.subplot(gs[0, 0])
    sns.barplot(x='gang_id', y='funded_ratio', data=df, palette='viridis', ax=ax1)
    ax1.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    ax1.text(len(df)-1, overall_ratio+0.01, f'Overall average: {overall_ratio:.3f}', 
             fontsize=12, color='red', ha='right')
    ax1.set_title('Funded/Created Node Ratio in Top100 Phishing Gangs', fontsize=14)
    ax1.set_xlabel('Gang ID', fontsize=10)
    ax1.set_ylabel('Funded/Created Ratio', fontsize=10)
    # ax1.tick_params(axis='x', rotation=90, labelsize=6)
    ax1.set_xticks([])
    
    # Plot 2: Ratio distribution boxplot
    ax2 = plt.subplot(gs[0, 1])
    sns.boxplot(y='funded_ratio', data=df, color='skyblue', ax=ax2)
    ax2.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    ax2.text(0.5, overall_ratio+0.01, f'Overall average: {overall_ratio:.3f}', 
             fontsize=12, color='red', ha='center')
    ax2.set_title('Ratio Distribution Boxplot', fontsize=14)
    ax2.set_ylabel('Funded/Created Ratio', fontsize=10)
    
    # Plot 3: Ratio vs Gang Size scatter plot
    ax3 = plt.subplot(gs[1, 0])
    scatter = sns.scatterplot(x='total_nodes', y='funded_ratio', data=df, 
                              size='total_nodes', sizes=(50, 500),
                              hue='total_nodes', palette='viridis',
                              alpha=0.8, ax=ax3)
    ax3.axhline(y=overall_ratio, color='red', linestyle='--', linewidth=2)
    ax3.text(df['total_nodes'].max()*0.95, overall_ratio+0.01, 
             f'Overall average: {overall_ratio:.3f}', fontsize=12, color='red', ha='right')
    ax3.set_xscale('log')
    ax3.set_title('Relationship Between Gang Size and Funded/Created Ratio', fontsize=14)
    ax3.set_xlabel('Gang Size (log scale)', fontsize=10)
    ax3.set_ylabel('Funded/Created Ratio', fontsize=10)
    ax3.legend(title='Gang Size', loc='best')
    
    # Plot 4: Ratio distribution histogram
    ax4 = plt.subplot(gs[1, 1])
    sns.histplot(df['funded_ratio'], bins=20, kde=True, color='skyblue', ax=ax4)
    ax4.axvline(x=overall_ratio, color='red', linestyle='--', linewidth=2)
    ax4.text(overall_ratio+0.01, ax4.get_ylim()[1]*0.9, f'Overall average: {overall_ratio:.3f}', 
             fontsize=12, color='red', ha='left')
    ax4.set_title('Ratio Distribution Histogram', fontsize=14)
    ax4.set_xlabel('Funded/Created Ratio', fontsize=10)
    ax4.set_ylabel('Number of Gangs', fontsize=10)
    
    # Adjust layout
    plt.tight_layout()
    plt.savefig('funded_ratio_dashboard.png', dpi=300)
    plt.close()

# Main function
def main():
    # Load data (replace with your actual file path)
    data_file = '按连通分量满足启发式1比例-只有native.json'
    df = load_data(data_file)
    
    # Print summary statistics
    print("===== Key Statistics Summary =====")
    print(f"Total number of gangs: {len(df)}")
    print(f"Total phishing nodes: {df['total_nodes'].sum():,}")
    print(f"Total funded/created nodes: {df['funded_nodes'].sum():,}")
    print(f"Overall ratio: {df['funded_ratio'].mean():.4f}")
    print(f"Minimum ratio: {df['funded_ratio'].min():.4f}")
    print(f"Maximum ratio: {df['funded_ratio'].max():.4f}")
    print(f"Median ratio: {df['funded_ratio'].median():.4f}")
    
    # Create visualizations
    plot_ratio_distribution(df)
    plot_ratio_vs_size(df)
    plot_ratio_boxplot(df)
    plot_dashboard(df)
    
    print("\nVisualizations generated: funded_ratio_distribution.png, ratio_vs_size.png, ratio_boxplot.png, funded_ratio_dashboard.png")

if __name__ == "__main__":
    main()