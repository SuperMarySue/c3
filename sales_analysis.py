import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
import os

warnings.filterwarnings('ignore')

# 可视化配置 - 从硬编码中提取
VISUAL_CONFIG = {
    'font_family': ['SimHei', 'Microsoft YaHei', 'DejaVu Sans'],
    'figure_size': (18, 12),
    'title_fontsize': 16,
    'label_fontsize': 11,
    'subtitle_fontsize': 12,
    'text_fontsize': 9,
    'dpi': 150,
    'colors': {
        'trend': '#2E86AB',
        'histogram': '#A23B72',
        'barh': 'Set3',
        'pie': 'Pastel1',
        'stacked': 'Set2',
        'boxplot': 'Set2'
    }
}

# 数据保存配置
SAVE_CONFIG = {
    'output_dir': 'analysis_results',
    'format': 'csv',
    'encoding': 'utf-8-sig'
}

plt.rcParams['font.sans-serif'] = VISUAL_CONFIG['font_family']
plt.rcParams['axes.unicode_minus'] = False

np.random.seed(42)

def generate_mock_data(n_records=2000):
    categories = ['电子产品', '服装鞋帽', '食品饮料', '家居用品', '运动户外', '图书音像']
    products = {
        '电子产品': ['智能手机', '笔记本电脑', '蓝牙耳机', '智能手表', '平板电脑'],
        '服装鞋帽': ['男士T恤', '女士连衣裙', '运动鞋', '牛仔裤', '羽绒服'],
        '食品饮料': ['有机牛奶', '进口红酒', '坚果礼盒', '咖啡豆', '茶叶'],
        '家居用品': ['吸尘器', '电饭煲', '四件套', '收纳箱', '空气净化器'],
        '运动户外': ['跑步机', '瑜伽垫', '登山包', '帐篷', '健身器材'],
        '图书音像': ['小说', '教育类书籍', '音乐CD', '儿童绘本', '杂志']
    }
    regions = ['华东', '华南', '华北', '华中', '西南', '西北', '东北']
    payment_methods = ['支付宝', '微信支付', '银行卡', '货到付款']
    genders = ['男', '女']
    
    start_date = datetime(2023, 1, 1)
    
    data = []
    for i in range(n_records):
        category = np.random.choice(categories)
        product = np.random.choice(products[category])
        
        if category == '电子产品':
            price = np.random.uniform(500, 8000)
            quantity = np.random.randint(1, 3)
        elif category == '服装鞋帽':
            price = np.random.uniform(50, 800)
            quantity = np.random.randint(1, 5)
        elif category == '食品饮料':
            price = np.random.uniform(20, 300)
            quantity = np.random.randint(1, 10)
        elif category == '家居用品':
            price = np.random.uniform(100, 2000)
            quantity = np.random.randint(1, 3)
        elif category == '运动户外':
            price = np.random.uniform(80, 3000)
            quantity = np.random.randint(1, 3)
        else:
            price = np.random.uniform(20, 150)
            quantity = np.random.randint(1, 8)
        
        order_date = start_date + timedelta(days=np.random.randint(0, 365))
        
        record = {
            'order_id': f'ORD{str(i+1).zfill(6)}',
            'order_date': order_date,
            'product_name': product,
            'category': category,
            'quantity': quantity,
            'unit_price': round(price, 2),
            'customer_age': np.random.randint(18, 65),
            'customer_gender': np.random.choice(genders),
            'region': np.random.choice(regions),
            'payment_method': np.random.choice(payment_methods)
        }
        data.append(record)
    
    df = pd.DataFrame(data)
    df['order_date'] = pd.to_datetime(df['order_date'])
    df['total_amount'] = df['quantity'] * df['unit_price']
    
    return df

def remove_outliers_by_iqr(series, iqr_factor=1.5):
    """使用IQR方法检测并移除异常值"""
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - iqr_factor * IQR
    upper_bound = Q3 + iqr_factor * IQR
    return (series >= lower_bound) & (series <= upper_bound)

def data_cleaning(df):
    print("=" * 60)
    print("一、数据清洗与预处理")
    print("=" * 60)
    
    print(f"\n原始数据量: {len(df)} 条记录")
    print(f"\n缺失值统计:\n{df.isnull().sum()}")
    
    df_clean = df.dropna()
    
    # 对多个字段进行系统性异常值检测
    outliers_removed = {}
    
    # 1. 单价异常值检测
    mask_unit_price = remove_outliers_by_iqr(df_clean['unit_price'])
    outliers_removed['unit_price'] = len(df_clean) - mask_unit_price.sum()
    df_clean = df_clean[mask_unit_price]
    
    # 2. 总金额异常值检测
    mask_total = remove_outliers_by_iqr(df_clean['total_amount'])
    outliers_removed['total_amount'] = len(df_clean) - mask_total.sum()
    df_clean = df_clean[mask_total]
    
    # 3. 购买数量异常值检测
    mask_quantity = remove_outliers_by_iqr(df_clean['quantity'])
    outliers_removed['quantity'] = len(df_clean) - mask_quantity.sum()
    df_clean = df_clean[mask_quantity]
    
    # 4. 业务规则过滤
    df_clean = df_clean[(df_clean['quantity'] > 0) & (df_clean['quantity'] <= 100)]
    df_clean = df_clean[(df_clean['customer_age'] >= 18) & (df_clean['customer_age'] <= 80)]
    
    print(f"\n清洗后数据量: {len(df_clean)} 条记录")
    print("\n各字段异常值移除数量:")
    for field, count in outliers_removed.items():
        print(f"  {field}: {count} 条")
    
    return df_clean

def data_preprocessing(df):
    """数据预处理：添加衍生字段，不修改原始DataFrame"""
    df_processed = df.copy()
    df_processed['month'] = df_processed['order_date'].dt.month
    
    df_processed['age_group'] = pd.cut(df_processed['customer_age'], 
                                     bins=[17, 25, 35, 45, 55, 80],
                                     labels=['18-25岁', '26-35岁', '36-45岁', '46-55岁', '56岁以上'])
    
    return df_processed

def save_analysis_results(results_dict, output_dir=None):
    """保存分析结果到CSV文件"""
    if output_dir is None:
        output_dir = SAVE_CONFIG['output_dir']
    
    try:
        os.makedirs(output_dir, exist_ok=True)
        
        for name, df in results_dict.items():
            if isinstance(df, pd.DataFrame) or isinstance(df, pd.Series):
                file_path = os.path.join(output_dir, f"{name}.{SAVE_CONFIG['format']}")
                df.to_csv(file_path, encoding=SAVE_CONFIG['encoding'], index=True)
                print(f"  已保存: {file_path}")
        
        return True
    except Exception as e:
        print(f"  保存失败: {str(e)}")
        return False

def basic_statistics(df):
    print("\n" + "=" * 60)
    print("二、基础统计分析")
    print("=" * 60)
    
    print("\n【销售额基本统计量】")
    stats = df['total_amount'].describe()
    print(f"  总订单数: {len(df)}")
    print(f"  总销售额: ¥{df['total_amount'].sum():,.2f}")
    print(f"  平均订单金额: ¥{stats['mean']:,.2f}")
    print(f"  中位数订单金额: ¥{stats['50%']:,.2f}")
    print(f"  标准差: ¥{stats['std']:,.2f}")
    print(f"  最小订单金额: ¥{stats['min']:,.2f}")
    print(f"  最大订单金额: ¥{stats['max']:,.2f}")
    
    print("\n【按月份统计销售额】")
    monthly_sales = df.groupby('month')['total_amount'].agg(['sum', 'count', 'mean'])
    monthly_sales.columns = ['销售额', '订单数', '平均订单金额']
    print(monthly_sales.round(2))
    
    print("\n【按商品类别统计】")
    category_stats = df.groupby('category').agg({
        'total_amount': ['sum', 'mean', 'count'],
        'quantity': 'sum'
    }).round(2)
    category_stats.columns = ['销售额', '平均订单金额', '订单数', '总销量']
    category_stats = category_stats.sort_values('销售额', ascending=False)
    print(category_stats)
    
    print("\n【按地区统计】")
    region_stats = df.groupby('region').agg({
        'total_amount': ['sum', 'mean', 'count'],
        'order_id': 'nunique'
    }).round(2)
    region_stats.columns = ['销售额', '平均订单金额', '订单数', '客户数']
    region_stats = region_stats.sort_values('销售额', ascending=False)
    print(region_stats)
    
    print("\n【按支付方式统计】")
    payment_stats = df.groupby('payment_method').agg({
        'total_amount': ['sum', 'count', 'mean']
    }).round(2)
    payment_stats.columns = ['销售额', '订单数', '平均订单金额']
    payment_stats = payment_stats.sort_values('销售额', ascending=False)
    print(payment_stats)
    
    return monthly_sales, category_stats, region_stats, payment_stats

def advanced_statistics(df):
    print("\n" + "=" * 60)
    print("三、高级统计分析")
    print("=" * 60)
    
    print("\n【不同年龄段消费分析】")
    age_stats = df.groupby('age_group').agg({
        'total_amount': ['sum', 'mean', 'count'],
        'quantity': 'mean'
    }).round(2)
    age_stats.columns = ['总消费额', '平均消费', '人数', '平均购买数量']
    print(age_stats)
    
    print("\n【不同性别消费偏好】")
    gender_stats = df.groupby('customer_gender').agg({
        'total_amount': ['sum', 'mean', 'count'],
        'category': lambda x: x.value_counts().index[0]
    }).round(2)
    gender_stats.columns = ['总消费额', '平均消费', '人数', '最偏好品类']
    print(gender_stats)
    
    print("\n【各品类销售额占比】")
    category_ratio = df.groupby('category')['total_amount'].sum()
    category_ratio = (category_ratio / category_ratio.sum() * 100).round(2)
    category_ratio = category_ratio.sort_values(ascending=False)
    print(category_ratio)
    print(f"\n总占比: {category_ratio.sum():.2f}%")
    
    return age_stats, gender_stats, category_ratio

def create_visualizations(df, config=None):
    if config is None:
        config = VISUAL_CONFIG
    
    print("\n" + "=" * 60)
    print("四、数据可视化")
    print("=" * 60)
    
    try:
        fig, axes = plt.subplots(2, 3, figsize=config['figure_size'])
        fig.suptitle('电商平台2023年度销售数据分析报告', 
                     fontsize=config['title_fontsize'], 
                     fontweight='bold')
        
        monthly_sales = df.groupby('month')['total_amount'].sum()
        axes[0, 0].plot(monthly_sales.index, monthly_sales.values, marker='o', 
                        linewidth=2, markersize=8, color=config['colors']['trend'])
        axes[0, 0].fill_between(monthly_sales.index, monthly_sales.values, 
                                alpha=0.3, color=config['colors']['trend'])
        axes[0, 0].set_xlabel('月份', fontsize=config['label_fontsize'])
        axes[0, 0].set_ylabel('销售额（元）', fontsize=config['label_fontsize'])
        axes[0, 0].set_title('月度销售额趋势', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        axes[0, 0].set_xticks(range(1, 13))
        axes[0, 0].grid(True, alpha=0.3)
        for i, v in enumerate(monthly_sales.values):
            axes[0, 0].text(i+1, v + monthly_sales.max()*0.02, f'¥{v/10000:.1f}万', 
                           ha='center', fontsize=config['text_fontsize'])
        
        category_sales = df.groupby('category')['quantity'].sum().sort_values(ascending=True)
        colors = plt.cm.get_cmap(config['colors']['barh'])(np.linspace(0, 1, len(category_sales)))
        bars = axes[0, 1].barh(category_sales.index, category_sales.values, color=colors)
        axes[0, 1].set_xlabel('销售数量', fontsize=config['label_fontsize'])
        axes[0, 1].set_title('各品类销量统计', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
        for bar, v in zip(bars, category_sales.values):
            axes[0, 1].text(v + 50, bar.get_y() + bar.get_height()/2, 
                           f'{v}', va='center', fontsize=config['text_fontsize'])
        
        region_sales = df.groupby('region')['total_amount'].sum()
        colors = plt.cm.get_cmap(config['colors']['pie'])(np.linspace(0, 1, len(region_sales)))
        wedges, texts, autotexts = axes[0, 2].pie(region_sales.values, labels=region_sales.index,
                                                   autopct='%1.1f%%', colors=colors,
                                                   explode=[0.02]*len(region_sales))
        axes[0, 2].set_title('各地区销售额占比', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        
        axes[1, 0].hist(df['customer_age'], bins=20, color=config['colors']['histogram'], 
                         edgecolor='white', alpha=0.7)
        axes[1, 0].axvline(df['customer_age'].mean(), color='red', linestyle='--',
                            linewidth=2, label=f'平均值: {df["customer_age"].mean():.1f}岁')
        axes[1, 0].set_xlabel('年龄', fontsize=config['label_fontsize'])
        axes[1, 0].set_ylabel('人数', fontsize=config['label_fontsize'])
        axes[1, 0].set_title('客户年龄分布', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        payment_sales = df.groupby(['payment_method', 'category'])['total_amount'].sum().unstack()
        payment_sales.plot(kind='bar', stacked=True, ax=axes[1, 1], 
                           colormap=config['colors']['stacked'], edgecolor='white')
        axes[1, 1].set_xlabel('支付方式', fontsize=config['label_fontsize'])
        axes[1, 1].set_ylabel('销售额（元）', fontsize=config['label_fontsize'])
        axes[1, 1].set_title('支付方式与销售额关系', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        axes[1, 1].legend(title='商品类别', bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        category_amount = df.groupby('category')['total_amount'].sum()
        bp = axes[1, 2].boxplot([df[df['category'] == cat]['total_amount'].values 
                                 for cat in category_amount.index],
                                labels=category_amount.index, patch_artist=True)
        colors = plt.cm.get_cmap(config['colors']['boxplot'])(np.linspace(0, 1, len(category_amount)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
        axes[1, 2].set_xlabel('商品类别', fontsize=config['label_fontsize'])
        axes[1, 2].set_ylabel('订单金额（元）', fontsize=config['label_fontsize'])
        axes[1, 2].set_title('各品类订单金额分布', fontsize=config['subtitle_fontsize'], 
                             fontweight='bold')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig('sales_analysis_report.png', dpi=config['dpi'], bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
        plt.show()
        print("\n可视化图表已保存至: sales_analysis_report.png")
        
    except Exception as e:
        print(f"\n可视化生成失败: {str(e)}")
        print("请检查字体配置或磁盘空间。")

def generate_conclusions(df):
    print("\n" + "=" * 60)
    print("五、分析结论与建议")
    print("=" * 60)
    
    total_sales = df['total_amount'].sum()
    top_category = df.groupby('category')['total_amount'].sum().idxmax()
    top_region = df.groupby('region')['total_amount'].sum().idxmax()
    top_payment = df.groupby('payment_method')['total_amount'].sum().idxmax()
    
    monthly_sales = df.groupby('month')['total_amount'].sum()
    peak_month = monthly_sales.idxmax()
    low_month = monthly_sales.idxmin()
    
    age_group_spending = df.groupby('age_group')['total_amount'].mean()
    top_age_group = age_group_spending.idxmax()
    
    print(f"""
【核心发现】

1. 销售概况
   - 2023年度总销售额: ¥{total_sales:,.2f}
   - 总订单数: {len(df)} 单
   - 平均客单价: ¥{df['total_amount'].mean():,.2f}

2. 重点品类与地区
   - 销售额最高品类: {top_category}
   - 销售额最高地区: {top_region}
   - 最常用支付方式: {top_payment}

3. 时间特征
   - 销售峰值月份: {peak_month}月（¥{monthly_sales[peak_month]:,.2f}）
   - 销售低谷月份: {low_month}月（¥{monthly_sales[low_month]:,.2f}）

4. 客户特征
   - 消费能力最强的年龄段: {top_age_group}
   - 客户年龄范围: {df['customer_age'].min()}-{df['customer_age'].max()}岁

【业务建议】

1. 重点发展{top_category}品类，增加库存和营销投入

2. 关注{top_region}地区市场，考虑在该地区开设线下体验店

3. 针对{top_age_group}目标客户群体设计专属营销活动

4. 优化{top_payment}支付渠道的用户体验

5. 在{peak_month}月销售高峰期提前做好备货和服务准备

6. 分析{low_month}月销售低迷原因，制定针对性的促销活动
""")

def main():
    print("\n" + "=" * 60)
    print("  电商平台2023年度销售数据分析")
    print("=" * 60)
    
    try:
        df = generate_mock_data(2000)
        
        print("\n【原始数据预览】")
        print(df.head(10))
        
        df_clean = data_cleaning(df)
        
        df_processed = data_preprocessing(df_clean)
        
        monthly_sales, category_stats, region_stats, payment_stats = basic_statistics(df_processed)
        
        age_stats, gender_stats, category_ratio = advanced_statistics(df_processed)
        
        print("\n" + "=" * 60)
        print("正在保存分析结果...")
        print("=" * 60)
        results_to_save = {
            'monthly_sales': monthly_sales,
            'category_stats': category_stats,
            'region_stats': region_stats,
            'payment_stats': payment_stats,
            'age_stats': age_stats,
            'gender_stats': gender_stats,
            'category_ratio': category_ratio,
            'cleaned_data': df_clean
        }
        save_analysis_results(results_to_save)
        
        create_visualizations(df_processed)
        
        generate_conclusions(df_processed)
        
        print("\n" + "=" * 60)
        print("分析完成！")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n程序执行出错: {str(e)}")
        print("请检查数据或配置后重试。")

if __name__ == "__main__":
    main()