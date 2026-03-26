"""
销售数据分析模块
解决以下架构问题：
1. 函数职责划分清晰 - 数据预处理与统计分析分离
2. 完善的数据清洗逻辑 - 系统性异常值检测
3. 数据保存功能 - 支持CSV/Excel导出
4. 可配置的可视化 - 提取硬编码为配置参数
5. 完善的错误处理 - try-except包裹关键操作
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
from pathlib import Path
import logging
import warnings

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class ChartConfig:
    """图表配置类 - 解决硬编码问题"""
    figsize: Tuple[int, int] = (12, 6)
    dpi: int = 100
    title_fontsize: int = 14
    label_fontsize: int = 12
    title_color: str = '#333333'
    label_color: str = '#666666'
    grid_alpha: float = 0.3
    bar_color: str = '#4A90D9'
    line_color: str = '#E74C3C'
    pie_colors: List[str] = field(default_factory=lambda: ['#4A90D9', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6'])
    font_family: str = 'SimHei'
    output_dir: str = './output'
    
    def __post_init__(self):
        self._setup_chinese_font()
    
    def _setup_chinese_font(self) -> None:
        """配置中文字体支持"""
        try:
            available_fonts = [f.name for f in fm.fontManager.ttflist]
            if self.font_family in available_fonts:
                plt.rcParams['font.sans-serif'] = [self.font_family]
            else:
                fallback_fonts = ['Microsoft YaHei', 'SimSun', 'KaiTi', 'Arial Unicode MS']
                for font in fallback_fonts:
                    if font in available_fonts:
                        plt.rcParams['font.sans-serif'] = [font]
                        logger.info(f"使用备用字体: {font}")
                        break
                else:
                    logger.warning("未找到中文字体，图表中文可能显示为方块")
            plt.rcParams['axes.unicode_minus'] = False
        except Exception as e:
            logger.warning(f"字体配置失败: {e}")


@dataclass
class DataCleaningConfig:
    """数据清洗配置类"""
    unit_price_iqr_multiplier: float = 1.5
    total_amount_iqr_multiplier: float = 1.5
    quantity_iqr_multiplier: float = 1.5
    remove_duplicates: bool = True
    fill_missing_strategy: str = 'mean'
    min_unit_price: float = 0.01
    max_unit_price: float = 100000.0
    min_quantity: int = 1
    max_quantity: int = 10000


class DataPreprocessor:
    """数据预处理类 - 职责：数据清洗和预处理，不进行统计分析"""
    
    def __init__(self, config: Optional[DataCleaningConfig] = None):
        self.config = config or DataCleaningConfig()
        self.cleaning_report: Dict[str, Any] = {}
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        执行完整的数据预处理流程
        返回清洗后的DataFrame副本，不修改原始数据
        """
        try:
            df_clean = df.copy()
            self.cleaning_report = {
                'original_rows': len(df_clean),
                'original_columns': list(df_clean.columns)
            }
            
            df_clean = self._handle_missing_values(df_clean)
            df_clean = self._remove_duplicates(df_clean)
            df_clean = self._detect_and_handle_outliers(df_clean)
            df_clean = self._validate_data_ranges(df_clean)
            df_clean = self._add_derived_columns(df_clean)
            
            self.cleaning_report['final_rows'] = len(df_clean)
            self.cleaning_report['rows_removed'] = self.cleaning_report['original_rows'] - len(df_clean)
            
            logger.info(f"数据预处理完成: {self.cleaning_report['original_rows']} -> {self.cleaning_report['final_rows']} 行")
            return df_clean
            
        except Exception as e:
            logger.error(f"数据预处理失败: {e}")
            raise
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """处理缺失值"""
        missing_before = df.isnull().sum().sum()
        
        numeric_cols = df.select_dtypes(include=['number']).columns
        for col in numeric_cols:
            if df[col].isnull().any():
                if self.config.fill_missing_strategy == 'mean':
                    df[col].fillna(df[col].mean(), inplace=True)
                elif self.config.fill_missing_strategy == 'median':
                    df[col].fillna(df[col].median(), inplace=True)
                elif self.config.fill_missing_strategy == 'zero':
                    df[col].fillna(0, inplace=True)
        
        missing_after = df.isnull().sum().sum()
        self.cleaning_report['missing_values_filled'] = missing_before - missing_after
        return df
    
    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """移除重复记录"""
        if self.config.remove_duplicates:
            duplicates_before = df.duplicated().sum()
            df.drop_duplicates(inplace=True)
            self.cleaning_report['duplicates_removed'] = duplicates_before
        return df
    
    def _detect_and_handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """系统性异常值检测 - 对多个字段进行IQR检测"""
        outlier_counts = {}
        
        outlier_cols = {
            'unit_price': self.config.unit_price_iqr_multiplier,
            'total_amount': self.config.total_amount_iqr_multiplier,
            'quantity': self.config.quantity_iqr_multiplier
        }
        
        for col, multiplier in outlier_cols.items():
            if col in df.columns:
                outliers = self._detect_outliers_iqr(df[col], multiplier)
                outlier_counts[col] = outliers.sum()
                df = df[~outliers]
        
        self.cleaning_report['outliers_detected'] = outlier_counts
        return df
    
    def _detect_outliers_iqr(self, series: pd.Series, multiplier: float) -> pd.Series:
        """使用IQR方法检测异常值"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        return (series < lower_bound) | (series > upper_bound)
    
    def _validate_data_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """验证数据范围合理性"""
        if 'unit_price' in df.columns:
            df = df[(df['unit_price'] >= self.config.min_unit_price) & 
                    (df['unit_price'] <= self.config.max_unit_price)]
        
        if 'quantity' in df.columns:
            df = df[(df['quantity'] >= self.config.min_quantity) & 
                    (df['quantity'] <= self.config.max_quantity)]
        
        return df
    
    def _add_derived_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """添加派生列 - 数据预处理的一部分"""
        if 'date' in df.columns:
            try:
                df['date'] = pd.to_datetime(df['date'])
                df['month'] = df['date'].dt.month
                df['year'] = df['date'].dt.year
                df['weekday'] = df['date'].dt.dayofweek
            except Exception as e:
                logger.warning(f"日期列转换失败: {e}")
        
        if 'unit_price' in df.columns and 'quantity' in df.columns:
            if 'total_amount' not in df.columns:
                df['total_amount'] = df['unit_price'] * df['quantity']
        
        return df
    
    def get_cleaning_report(self) -> Dict[str, Any]:
        """获取数据清洗报告"""
        return self.cleaning_report.copy()


class StatisticsAnalyzer:
    """统计分析类 - 职责：仅进行统计分析，不修改数据"""
    
    def __init__(self):
        self.statistics_results: Dict[str, Any] = {}
    
    def analyze(self, df: pd.DataFrame) -> Dict[str, Any]:
        """执行完整的统计分析"""
        try:
            self.statistics_results = {
                'basic_stats': self._calculate_basic_statistics(df),
                'monthly_stats': self._calculate_monthly_statistics(df),
                'product_stats': self._calculate_product_statistics(df),
                'summary': self._generate_summary(df)
            }
            return self.statistics_results
        except Exception as e:
            logger.error(f"统计分析失败: {e}")
            raise
    
    def _calculate_basic_statistics(self, df: pd.DataFrame) -> Dict[str, float]:
        """计算基础统计指标"""
        stats = {}
        
        numeric_cols = ['unit_price', 'quantity', 'total_amount']
        for col in numeric_cols:
            if col in df.columns:
                stats[f'{col}_mean'] = df[col].mean()
                stats[f'{col}_median'] = df[col].median()
                stats[f'{col}_std'] = df[col].std()
                stats[f'{col}_min'] = df[col].min()
                stats[f'{col}_max'] = df[col].max()
        
        stats['total_transactions'] = len(df)
        stats['total_revenue'] = df['total_amount'].sum() if 'total_amount' in df.columns else 0
        
        return stats
    
    def _calculate_monthly_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算月度统计"""
        if 'month' not in df.columns:
            return pd.DataFrame()
        
        monthly = df.groupby('month').agg({
            'total_amount': ['sum', 'mean', 'count'],
            'quantity': 'sum'
        }).round(2)
        
        monthly.columns = ['月销售额', '月均订单金额', '订单数', '销售数量']
        return monthly
    
    def _calculate_product_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """计算产品统计"""
        if 'product' not in df.columns:
            return pd.DataFrame()
        
        product_stats = df.groupby('product').agg({
            'total_amount': 'sum',
            'quantity': 'sum',
            'unit_price': 'mean'
        }).round(2)
        
        product_stats.columns = ['总销售额', '总销量', '平均单价']
        product_stats = product_stats.sort_values('总销售额', ascending=False)
        return product_stats
    
    def _generate_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """生成分析摘要"""
        summary = {
            'data_range': f"{df['date'].min()} 至 {df['date'].max()}" if 'date' in df.columns else 'N/A',
            'unique_products': df['product'].nunique() if 'product' in df.columns else 0,
            'avg_order_value': df['total_amount'].mean() if 'total_amount' in df.columns else 0
        }
        return summary
    
    def get_results(self) -> Dict[str, Any]:
        """获取分析结果"""
        return self.statistics_results.copy()


class DataExporter:
    """数据导出类 - 职责：将分析结果保存为文件"""
    
    def __init__(self, output_dir: str = './output'):
        self.output_dir = Path(output_dir)
        self._ensure_output_dir()
    
    def _ensure_output_dir(self) -> None:
        """确保输出目录存在"""
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.error(f"创建输出目录失败: {e}")
            raise
    
    def export_to_csv(self, df: pd.DataFrame, filename: str) -> Optional[str]:
        """导出DataFrame为CSV文件"""
        try:
            filepath = self.output_dir / f"{filename}.csv"
            df.to_csv(filepath, index=True, encoding='utf-8-sig')
            logger.info(f"CSV文件已保存: {filepath}")
            return str(filepath)
        except Exception as e:
            logger.error(f"CSV导出失败: {e}")
            return None
    
    def export_to_excel(self, df: pd.DataFrame, filename: str, sheet_name: str = 'Sheet1') -> Optional[str]:
        """导出DataFrame为Excel文件"""
        try:
            filepath = self.output_dir / f"{filename}.xlsx"
            df.to_excel(filepath, index=True, sheet_name=sheet_name)
            logger.info(f"Excel文件已保存: {filepath}")
            return str(filepath)
        except Exception as e:
            logger.error(f"Excel导出失败: {e}")
            return None
    
    def export_statistics_report(self, stats: Dict[str, Any], filename: str = 'statistics_report') -> Dict[str, Optional[str]]:
        """导出完整统计报告"""
        results = {}
        
        try:
            with pd.ExcelWriter(self.output_dir / f"{filename}.xlsx", engine='openpyxl') as writer:
                if 'basic_stats' in stats:
                    pd.DataFrame([stats['basic_stats']]).T.to_excel(writer, sheet_name='基础统计')
                
                if 'monthly_stats' in stats and not stats['monthly_stats'].empty:
                    stats['monthly_stats'].to_excel(writer, sheet_name='月度统计')
                
                if 'product_stats' in stats and not stats['product_stats'].empty:
                    stats['product_stats'].to_excel(writer, sheet_name='产品统计')
                
                if 'summary' in stats:
                    pd.DataFrame([stats['summary']]).T.to_excel(writer, sheet_name='分析摘要')
            
            results['excel'] = str(self.output_dir / f"{filename}.xlsx")
            logger.info(f"统计报告已保存: {results['excel']}")
            
        except ImportError:
            logger.warning("openpyxl未安装，尝试导出为CSV")
            for key, value in stats.items():
                if isinstance(value, pd.DataFrame) and not value.empty:
                    self.export_to_csv(value, f"{filename}_{key}")
                    results[f'csv_{key}'] = str(self.output_dir / f"{filename}_{key}.csv")
        except Exception as e:
            logger.error(f"统计报告导出失败: {e}")
        
        return results


class ChartGenerator:
    """图表生成类 - 职责：创建可视化图表"""
    
    def __init__(self, config: Optional[ChartConfig] = None):
        self.config = config or ChartConfig()
    
    def plot_monthly_sales(self, monthly_stats: pd.DataFrame, save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """绘制月度销售趋势图"""
        try:
            fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
            
            if monthly_stats.empty:
                logger.warning("月度统计数据为空，无法绘制图表")
                return None
            
            months = monthly_stats.index.tolist()
            sales = monthly_stats['月销售额'].values
            
            ax.bar(months, sales, color=self.config.bar_color, alpha=0.7, label='月销售额')
            ax.plot(months, sales, color=self.config.line_color, marker='o', linewidth=2, label='趋势线')
            
            ax.set_xlabel('月份', fontsize=self.config.label_fontsize, color=self.config.label_color)
            ax.set_ylabel('销售额', fontsize=self.config.label_fontsize, color=self.config.label_color)
            ax.set_title('月度销售趋势分析', fontsize=self.config.title_fontsize, color=self.config.title_color)
            ax.grid(True, alpha=self.config.grid_alpha)
            ax.legend()
            
            plt.tight_layout()
            
            if save_path:
                self._save_figure(fig, save_path)
            
            return fig
            
        except Exception as e:
            logger.error(f"月度销售图表生成失败: {e}")
            return None
    
    def plot_product_distribution(self, product_stats: pd.DataFrame, save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """绘制产品销售分布饼图"""
        try:
            fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
            
            if product_stats.empty:
                logger.warning("产品统计数据为空，无法绘制图表")
                return None
            
            top_products = product_stats.head(5)
            products = top_products.index.tolist()
            sales = top_products['总销售额'].values
            
            wedges, texts, autotexts = ax.pie(
                sales, 
                labels=products, 
                autopct='%1.1f%%',
                colors=self.config.pie_colors[:len(products)],
                startangle=90
            )
            
            ax.set_title('产品销售分布', fontsize=self.config.title_fontsize, color=self.config.title_color)
            
            plt.tight_layout()
            
            if save_path:
                self._save_figure(fig, save_path)
            
            return fig
            
        except Exception as e:
            logger.error(f"产品分布图表生成失败: {e}")
            return None
    
    def plot_sales_histogram(self, df: pd.DataFrame, save_path: Optional[str] = None) -> Optional[plt.Figure]:
        """绘制销售额分布直方图"""
        try:
            fig, ax = plt.subplots(figsize=self.config.figsize, dpi=self.config.dpi)
            
            if 'total_amount' not in df.columns:
                logger.warning("缺少total_amount列，无法绘制直方图")
                return None
            
            ax.hist(df['total_amount'], bins=30, color=self.config.bar_color, alpha=0.7, edgecolor='white')
            
            ax.set_xlabel('订单金额', fontsize=self.config.label_fontsize, color=self.config.label_color)
            ax.set_ylabel('频次', fontsize=self.config.label_fontsize, color=self.config.label_color)
            ax.set_title('订单金额分布', fontsize=self.config.title_fontsize, color=self.config.title_color)
            ax.grid(True, alpha=self.config.grid_alpha)
            
            plt.tight_layout()
            
            if save_path:
                self._save_figure(fig, save_path)
            
            return fig
            
        except Exception as e:
            logger.error(f"销售额直方图生成失败: {e}")
            return None
    
    def _save_figure(self, fig: plt.Figure, save_path: str) -> None:
        """保存图表到文件"""
        try:
            fig.savefig(save_path, dpi=self.config.dpi, bbox_inches='tight')
            logger.info(f"图表已保存: {save_path}")
        except Exception as e:
            logger.error(f"图表保存失败: {e}")


class SalesAnalysisPipeline:
    """销售分析流水线 - 整合所有模块"""
    
    def __init__(
        self,
        chart_config: Optional[ChartConfig] = None,
        cleaning_config: Optional[DataCleaningConfig] = None
    ):
        self.chart_config = chart_config or ChartConfig()
        self.cleaning_config = cleaning_config or DataCleaningConfig()
        
        self.preprocessor = DataPreprocessor(self.cleaning_config)
        self.analyzer = StatisticsAnalyzer()
        self.exporter = DataExporter(self.chart_config.output_dir)
        self.chart_generator = ChartGenerator(self.chart_config)
    
    def run(self, df: pd.DataFrame, export_results: bool = True) -> Dict[str, Any]:
        """执行完整的分析流水线"""
        results = {
            'success': False,
            'cleaned_data': None,
            'statistics': None,
            'exported_files': None,
            'errors': []
        }
        
        try:
            logger.info("开始销售数据分析...")
            
            logger.info("步骤1: 数据预处理")
            cleaned_df = self.preprocessor.preprocess(df)
            results['cleaned_data'] = cleaned_df
            results['cleaning_report'] = self.preprocessor.get_cleaning_report()
            
            logger.info("步骤2: 统计分析")
            stats = self.analyzer.analyze(cleaned_df)
            results['statistics'] = stats
            
            if export_results:
                logger.info("步骤3: 导出分析结果")
                exported = self.exporter.export_statistics_report(stats)
                results['exported_files'] = exported
            
            logger.info("步骤4: 生成可视化图表")
            charts = self._generate_all_charts(cleaned_df, stats)
            results['charts'] = charts
            
            results['success'] = True
            logger.info("分析完成!")
            
        except Exception as e:
            error_msg = f"分析流水线执行失败: {e}"
            logger.error(error_msg)
            results['errors'].append(error_msg)
        
        return results
    
    def _generate_all_charts(self, df: pd.DataFrame, stats: Dict[str, Any]) -> Dict[str, Optional[plt.Figure]]:
        """生成所有图表"""
        charts = {}
        output_dir = Path(self.chart_config.output_dir)
        
        if 'monthly_stats' in stats and not stats['monthly_stats'].empty:
            charts['monthly_sales'] = self.chart_generator.plot_monthly_sales(
                stats['monthly_stats'],
                str(output_dir / 'monthly_sales.png')
            )
        
        if 'product_stats' in stats and not stats['product_stats'].empty:
            charts['product_distribution'] = self.chart_generator.plot_product_distribution(
                stats['product_stats'],
                str(output_dir / 'product_distribution.png')
            )
        
        charts['sales_histogram'] = self.chart_generator.plot_sales_histogram(
            df,
            str(output_dir / 'sales_histogram.png')
        )
        
        return charts


def create_sample_data() -> pd.DataFrame:
    """创建示例数据用于测试"""
    import numpy as np
    from datetime import datetime, timedelta
    
    np.random.seed(42)
    
    products = ['产品A', '产品B', '产品C', '产品D', '产品E']
    n_records = 1000
    
    dates = [datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 365)) for _ in range(n_records)]
    
    data = {
        'date': dates,
        'product': np.random.choice(products, n_records),
        'unit_price': np.random.uniform(10, 500, n_records),
        'quantity': np.random.randint(1, 50, n_records)
    }
    
    df = pd.DataFrame(data)
    df['total_amount'] = df['unit_price'] * df['quantity']
    
    df.loc[np.random.choice(n_records, 20), 'unit_price'] = np.random.uniform(1000, 5000, 20)
    df.loc[np.random.choice(n_records, 15), 'quantity'] = np.random.randint(100, 500, 15)
    
    return df


def main():
    """主函数入口"""
    try:
        df = create_sample_data()
        print(f"加载示例数据: {len(df)} 条记录")
        
        chart_config = ChartConfig(
            figsize=(14, 7),
            output_dir='./sales_output',
            bar_color='#3498DB',
            line_color='#E74C3C'
        )
        
        cleaning_config = DataCleaningConfig(
            unit_price_iqr_multiplier=1.5,
            total_amount_iqr_multiplier=1.5,
            quantity_iqr_multiplier=1.5,
            fill_missing_strategy='median'
        )
        
        pipeline = SalesAnalysisPipeline(
            chart_config=chart_config,
            cleaning_config=cleaning_config
        )
        
        results = pipeline.run(df, export_results=True)
        
        if results['success']:
            print("\n=== 分析结果 ===")
            print(f"原始数据: {results['cleaning_report']['original_rows']} 行")
            print(f"清洗后数据: {results['cleaning_report']['final_rows']} 行")
            print(f"移除记录: {results['cleaning_report']['rows_removed']} 行")
            
            if results['statistics']:
                print("\n--- 基础统计 ---")
                basic = results['statistics']['basic_stats']
                print(f"总销售额: ¥{basic['total_revenue']:,.2f}")
                print(f"平均订单金额: ¥{basic['total_amount_mean']:,.2f}")
                print(f"订单总数: {basic['total_transactions']}")
            
            if results['exported_files']:
                print("\n--- 导出文件 ---")
                for file_type, path in results['exported_files'].items():
                    if path:
                        print(f"{file_type}: {path}")
        else:
            print("分析失败:")
            for error in results['errors']:
                print(f"  - {error}")
        
        return results
        
    except Exception as e:
        logger.error(f"程序执行失败: {e}")
        raise


if __name__ == '__main__':
    main()
