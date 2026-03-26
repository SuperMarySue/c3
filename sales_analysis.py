"""
销售数据分析模块
技术栈：Python + Pandas + Matplotlib

功能：
- 数据预处理（清洗、异常值检测）
- 统计分析
- 数据可视化
- 结果导出（CSV/Excel）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import os
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """可视化配置类"""
    # 字体配置
    font_family: str = 'SimHei'
    font_size_title: int = 14
    font_size_label: int = 12
    font_size_tick: int = 10
    
    # 图表尺寸
    figsize_default: Tuple[int, int] = (12, 6)
    figsize_pie: Tuple[int, int] = (10, 8)
    
    # 颜色配置
    color_palette: List[str] = None
    bar_color: str = '#4A90D9'
    line_color: str = '#E74C3C'
    
    # 样式配置
    grid_alpha: float = 0.3
    grid_linestyle: str = '--'
    
    def __post_init__(self):
        if self.color_palette is None:
            self.color_palette = ['#4A90D9', '#E74C3C', '#2ECC71', '#F39C12', 
                                  '#9B59B6', '#1ABC9C', '#E67E22', '#34495E']


@dataclass
class OutlierConfig:
    """异常值检测配置类"""
    # IQR方法配置
    iqr_multiplier: float = 1.5
    
    # 需要检测的字段及其配置
    columns_to_check: Dict[str, Dict[str, Any]] = None
    
    def __post_init__(self):
        if self.columns_to_check is None:
            self.columns_to_check = {
                'unit_price': {'method': 'iqr', 'description': '单价'},
                'total_amount': {'method': 'iqr', 'description': '总价'},
                'quantity': {'method': 'iqr', 'description': '数量'},
                'discount': {'method': 'bound', 'lower': 0, 'upper': 1, 'description': '折扣率'}
            }


class DataPreprocessor:
    """数据预处理类 - 负责数据清洗和转换"""
    
    def __init__(self, outlier_config: Optional[OutlierConfig] = None):
        self.outlier_config = outlier_config or OutlierConfig()
        self.cleaning_log: List[str] = []
    
    def add_month_column(self, df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
        """
        添加月份列
        
        Args:
            df: 原始DataFrame
            date_column: 日期列名
            
        Returns:
            添加了month列的DataFrame副本
        """
        df_copy = df.copy()
        try:
            df_copy['month'] = pd.to_datetime(df_copy[date_column]).dt.month
            self.cleaning_log.append(f"成功添加月份列，从 '{date_column}' 列提取")
            logger.info(f"成功添加月份列，从 '{date_column}' 列提取")
        except Exception as e:
            logger.error(f"添加月份列失败: {str(e)}")
            raise
        return df_copy
    
    def detect_outliers_iqr(self, series: pd.Series, multiplier: float = 1.5) -> pd.Series:
        """
        使用IQR方法检测异常值
        
        Args:
            series: 数据序列
            multiplier: IQR倍数
            
        Returns:
            异常值布尔掩码
        """
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - multiplier * IQR
        upper_bound = Q3 + multiplier * IQR
        return (series < lower_bound) | (series > upper_bound)
    
    def detect_outliers_bound(self, series: pd.Series, lower: float, upper: float) -> pd.Series:
        """
        使用边界值方法检测异常值
        
        Args:
            series: 数据序列
            lower: 下界
            upper: 上界
            
        Returns:
            异常值布尔掩码
        """
        return (series < lower) | (series > upper)
    
    def clean_outliers(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """
        系统性异常值清洗
        
        Args:
            df: 原始DataFrame
            
        Returns:
            (清洗后的DataFrame, 各字段异常值统计)
        """
        df_clean = df.copy()
        outlier_stats = {}
        
        for column, config in self.outlier_config.columns_to_check.items():
            if column not in df_clean.columns:
                logger.warning(f"列 '{column}' 不存在，跳过异常值检测")
                continue
            
            try:
                method = config.get('method', 'iqr')
                
                if method == 'iqr':
                    mask = self.detect_outliers_iqr(
                        df_clean[column], 
                        self.outlier_config.iqr_multiplier
                    )
                elif method == 'bound':
                    mask = self.detect_outliers_bound(
                        df_clean[column],
                        config.get('lower', -np.inf),
                        config.get('upper', np.inf)
                    )
                else:
                    logger.warning(f"未知的异常值检测方法: {method}")
                    continue
                
                outlier_count = mask.sum()
                outlier_stats[column] = int(outlier_count)
                
                if outlier_count > 0:
                    # 使用中位数填充异常值
                    median_value = df_clean.loc[~mask, column].median()
                    df_clean.loc[mask, column] = median_value
                    msg = f"列 '{column}' 检测到 {outlier_count} 个异常值，已用中位数 {median_value} 填充"
                    self.cleaning_log.append(msg)
                    logger.info(msg)
                    
            except Exception as e:
                logger.error(f"处理列 '{column}' 异常值时出错: {str(e)}")
                continue
        
        return df_clean, outlier_stats
    
    def preprocess(self, df: pd.DataFrame, date_column: str = 'date') -> Tuple[pd.DataFrame, Dict]:
        """
        完整的数据预处理流程
        
        Args:
            df: 原始DataFrame
            date_column: 日期列名
            
        Returns:
            (预处理后的DataFrame, 处理统计信息)
        """
        self.cleaning_log = []
        original_shape = df.shape
        
        try:
            # 1. 数据类型转换和基础清洗
            df_processed = df.copy()
            
            # 2. 添加月份列
            df_processed = self.add_month_column(df_processed, date_column)
            
            # 3. 异常值清洗
            df_processed, outlier_stats = self.clean_outliers(df_processed)
            
            # 4. 生成处理报告
            processing_report = {
                'original_shape': original_shape,
                'final_shape': df_processed.shape,
                'outlier_stats': outlier_stats,
                'cleaning_log': self.cleaning_log
            }
            
            logger.info(f"数据预处理完成: {original_shape} -> {df_processed.shape}")
            return df_processed, processing_report
            
        except Exception as e:
            logger.error(f"数据预处理失败: {str(e)}")
            raise


class StatisticsAnalyzer:
    """统计分析类 - 负责各类统计计算"""
    
    def __init__(self):
        self.results: Dict[str, pd.DataFrame] = {}
    
    def basic_statistics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        基础统计量计算
        
        Args:
            df: 预处理后的DataFrame
            
        Returns:
            基础统计表
        """
        try:
            stats = df.describe()
            self.results['basic_statistics'] = stats
            logger.info("基础统计量计算完成")
            return stats
        except Exception as e:
            logger.error(f"基础统计量计算失败: {str(e)}")
            raise
    
    def monthly_statistics(self, df: pd.DataFrame, 
                          value_column: str = 'total_amount') -> pd.DataFrame:
        """
        月度统计分析
        
        Args:
            df: 预处理后的DataFrame
            value_column: 统计值列名
            
        Returns:
            月度统计表
        """
        try:
            if 'month' not in df.columns:
                raise ValueError("DataFrame中缺少'month'列，请先进行预处理")
            
            monthly_stats = df.groupby('month').agg({
                value_column: ['sum', 'mean', 'count'],
                'quantity': 'sum'
            }).round(2)
            
            monthly_stats.columns = ['销售额', '平均订单额', '订单数', '销售数量']
            self.results['monthly_statistics'] = monthly_stats
            logger.info("月度统计计算完成")
            return monthly_stats
        except Exception as e:
            logger.error(f"月度统计计算失败: {str(e)}")
            raise
    
    def category_statistics(self, df: pd.DataFrame, 
                           category_column: str = 'category',
                           value_column: str = 'total_amount') -> pd.DataFrame:
        """
        品类统计分析
        
        Args:
            df: 预处理后的DataFrame
            category_column: 品类列名
            value_column: 统计值列名
            
        Returns:
            品类统计表
        """
        try:
            if category_column not in df.columns:
                raise ValueError(f"DataFrame中缺少'{category_column}'列")
            
            category_stats = df.groupby(category_column).agg({
                value_column: ['sum', 'mean', 'count'],
                'quantity': 'sum'
            }).round(2)
            
            category_stats.columns = ['销售额', '平均订单额', '订单数', '销售数量']
            category_stats = category_stats.sort_values('销售额', ascending=False)
            self.results['category_statistics'] = category_stats
            logger.info("品类统计计算完成")
            return category_stats
        except Exception as e:
            logger.error(f"品类统计计算失败: {str(e)}")
            raise
    
    def get_all_results(self) -> Dict[str, pd.DataFrame]:
        """获取所有统计结果"""
        return self.results.copy()


class DataExporter:
    """数据导出类 - 负责结果保存"""
    
    def __init__(self, output_dir: str = './output'):
        self.output_dir = output_dir
        self._ensure_output_dir()
    
    def _ensure_output_dir(self):
        """确保输出目录存在"""
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            logger.info(f"输出目录已就绪: {self.output_dir}")
        except Exception as e:
            logger.error(f"创建输出目录失败: {str(e)}")
            raise
    
    def export_to_csv(self, df: pd.DataFrame, filename: str) -> str:
        """
        导出为CSV文件
        
        Args:
            df: 要导出的DataFrame
            filename: 文件名（不含扩展名）
            
        Returns:
            保存的文件路径
        """
        try:
            filepath = os.path.join(self.output_dir, f"{filename}.csv")
            df.to_csv(filepath, index=True, encoding='utf-8-sig')
            logger.info(f"CSV文件已保存: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"导出CSV失败: {str(e)}")
            raise
    
    def export_to_excel(self, data_dict: Dict[str, pd.DataFrame], 
                       filename: str = 'analysis_results') -> str:
        """
        导出为Excel文件（多Sheet）
        
        Args:
            data_dict: 多个DataFrame的字典，key为sheet名
            filename: 文件名（不含扩展名）
            
        Returns:
            保存的文件路径
        """
        try:
            filepath = os.path.join(self.output_dir, f"{filename}.xlsx")
            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                for sheet_name, df in data_dict.items():
                    df.to_excel(writer, sheet_name=sheet_name, index=True)
            logger.info(f"Excel文件已保存: {filepath}")
            return filepath
        except ImportError:
            logger.error("导出Excel需要openpyxl，请安装: pip install openpyxl")
            raise
        except Exception as e:
            logger.error(f"导出Excel失败: {str(e)}")
            raise
    
    def export_processing_report(self, report: Dict, filename: str = 'processing_report') -> str:
        """
        导出处理报告为文本文件
        
        Args:
            report: 处理报告字典
            filename: 文件名（不含扩展名）
            
        Returns:
            保存的文件路径
        """
        try:
            filepath = os.path.join(self.output_dir, f"{filename}.txt")
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write("=" * 50 + "\n")
                f.write("数据处理报告\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 50 + "\n\n")
                
                f.write("【数据形状变化】\n")
                f.write(f"原始数据: {report['original_shape']}\n")
                f.write(f"处理后数据: {report['final_shape']}\n\n")
                
                f.write("【异常值统计】\n")
                for col, count in report['outlier_stats'].items():
                    f.write(f"  {col}: {count} 个异常值\n")
                f.write("\n")
                
                f.write("【处理日志】\n")
                for log in report['cleaning_log']:
                    f.write(f"  - {log}\n")
            
            logger.info(f"处理报告已保存: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"导出处理报告失败: {str(e)}")
            raise


class SalesVisualizer:
    """销售数据可视化类"""
    
    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()
        self._setup_font()
    
    def _setup_font(self):
        """设置中文字体"""
        try:
            plt.rcParams['font.sans-serif'] = [self.config.font_family]
            plt.rcParams['axes.unicode_minus'] = False
            logger.info(f"字体设置成功: {self.config.font_family}")
        except Exception as e:
            logger.warning(f"字体设置失败，将使用默认字体: {str(e)}")
    
    def _create_figure(self, figsize: Optional[Tuple[int, int]] = None) -> Tuple[plt.Figure, plt.Axes]:
        """创建图表"""
        figsize = figsize or self.config.figsize_default
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    
    def plot_monthly_trend(self, monthly_stats: pd.DataFrame, 
                          save_path: Optional[str] = None) -> Optional[str]:
        """
        绘制月度销售趋势图
        
        Args:
            monthly_stats: 月度统计数据
            save_path: 保存路径（可选）
            
        Returns:
            保存的文件路径或None
        """
        try:
            fig, ax = self._create_figure()
            
            months = monthly_stats.index
            sales = monthly_stats['销售额']
            
            ax.plot(months, sales, marker='o', linewidth=2, 
                   color=self.config.line_color, markersize=8)
            ax.fill_between(months, sales, alpha=0.3, color=self.config.line_color)
            
            ax.set_xlabel('月份', fontsize=self.config.font_size_label)
            ax.set_ylabel('销售额', fontsize=self.config.font_size_label)
            ax.set_title('月度销售趋势', fontsize=self.config.font_size_title)
            ax.grid(True, alpha=self.config.grid_alpha, linestyle=self.config.grid_linestyle)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"月度趋势图已保存: {save_path}")
                plt.close()
                return save_path
            else:
                plt.show()
                return None
                
        except Exception as e:
            logger.error(f"绘制月度趋势图失败: {str(e)}")
            raise
    
    def plot_category_distribution(self, category_stats: pd.DataFrame,
                                   save_path: Optional[str] = None,
                                   top_n: int = 10) -> Optional[str]:
        """
        绘制品类销售分布图
        
        Args:
            category_stats: 品类统计数据
            save_path: 保存路径（可选）
            top_n: 显示前N个品类
            
        Returns:
            保存的文件路径或None
        """
        try:
            fig, ax = self._create_figure()
            
            # 取前N个品类
            data = category_stats.head(top_n)
            categories = data.index
            sales = data['销售额']
            
            bars = ax.bar(range(len(categories)), sales, 
                         color=self.config.color_palette[:len(categories)])
            
            ax.set_xticks(range(len(categories)))
            ax.set_xticklabels(categories, rotation=45, ha='right')
            ax.set_xlabel('品类', fontsize=self.config.font_size_label)
            ax.set_ylabel('销售额', fontsize=self.config.font_size_label)
            ax.set_title(f'品类销售分布 (Top {top_n})', fontsize=self.config.font_size_title)
            ax.grid(True, axis='y', alpha=self.config.grid_alpha, 
                   linestyle=self.config.grid_linestyle)
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:,.0f}',
                       ha='center', va='bottom', fontsize=9)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"品类分布图已保存: {save_path}")
                plt.close()
                return save_path
            else:
                plt.show()
                return None
                
        except Exception as e:
            logger.error(f"绘制品类分布图失败: {str(e)}")
            raise
    
    def plot_sales_pie(self, category_stats: pd.DataFrame,
                      save_path: Optional[str] = None,
                      top_n: int = 8) -> Optional[str]:
        """
        绘制销售占比饼图
        
        Args:
            category_stats: 品类统计数据
            save_path: 保存路径（可选）
            top_n: 显示前N个品类，其余归为"其他"
            
        Returns:
            保存的文件路径或None
        """
        try:
            fig, ax = self._create_figure(self.config.figsize_pie)
            
            # 处理数据
            data = category_stats.head(top_n)
            other_sum = category_stats.iloc[top_n:]['销售额'].sum() if len(category_stats) > top_n else 0
            
            values = list(data['销售额']) + ([other_sum] if other_sum > 0 else [])
            labels = list(data.index) + (['其他'] if other_sum > 0 else [])
            
            colors = self.config.color_palette[:len(values)]
            
            wedges, texts, autotexts = ax.pie(
                values, labels=labels, autopct='%1.1f%%',
                colors=colors, startangle=90,
                textprops={'fontsize': self.config.font_size_tick}
            )
            
            ax.set_title('销售占比分布', fontsize=self.config.font_size_title)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                logger.info(f"销售占比图已保存: {save_path}")
                plt.close()
                return save_path
            else:
                plt.show()
                return None
                
        except Exception as e:
            logger.error(f"绘制销售占比图失败: {str(e)}")
            raise


class SalesAnalysisPipeline:
    """销售数据分析流程 orchestrator"""
    
    def __init__(self, 
                 output_dir: str = './output',
                 viz_config: Optional[VisualizationConfig] = None,
                 outlier_config: Optional[OutlierConfig] = None):
        self.preprocessor = DataPreprocessor(outlier_config)
        self.analyzer = StatisticsAnalyzer()
        self.exporter = DataExporter(output_dir)
        self.visualizer = SalesVisualizer(viz_config)
        self.output_dir = output_dir
        self.processing_report: Optional[Dict] = None
    
    def run(self, df: pd.DataFrame, 
            generate_charts: bool = True,
            export_results: bool = True) -> Dict[str, Any]:
        """
        执行完整的数据分析流程
        
        Args:
            df: 原始销售数据DataFrame
            generate_charts: 是否生成图表
            export_results: 是否导出结果
            
        Returns:
            包含所有结果的字典
        """
        results = {
            'success': False,
            'error': None,
            'statistics': {},
            'exported_files': [],
            'charts': []
        }
        
        try:
            # 1. 数据预处理
            logger.info("开始数据预处理...")
            df_processed, self.processing_report = self.preprocessor.preprocess(df)
            
            # 2. 统计分析
            logger.info("开始统计分析...")
            basic_stats = self.analyzer.basic_statistics(df_processed)
            monthly_stats = self.analyzer.monthly_statistics(df_processed)
            
            # 尝试品类统计（如果存在category列）
            try:
                category_stats = self.analyzer.category_statistics(df_processed)
                results['statistics']['category'] = category_stats
            except ValueError:
                logger.info("数据中不存在品类列，跳过品类统计")
                category_stats = None
            
            results['statistics']['basic'] = basic_stats
            results['statistics']['monthly'] = monthly_stats
            
            # 3. 导出结果
            if export_results:
                logger.info("开始导出结果...")
                
                # 导出处理报告
                report_path = self.exporter.export_processing_report(self.processing_report)
                results['exported_files'].append(report_path)
                
                # 导出统计结果到Excel
                all_stats = self.analyzer.get_all_results()
                if all_stats:
                    excel_path = self.exporter.export_to_excel(all_stats, 'statistics_results')
                    results['exported_files'].append(excel_path)
                
                # 单独导出月度统计到CSV
                monthly_csv = self.exporter.export_to_csv(monthly_stats, 'monthly_statistics')
                results['exported_files'].append(monthly_csv)
            
            # 4. 生成可视化
            if generate_charts:
                logger.info("开始生成可视化图表...")
                
                # 月度趋势图
                trend_path = os.path.join(self.output_dir, 'monthly_trend.png')
                self.visualizer.plot_monthly_trend(monthly_stats, trend_path)
                results['charts'].append(trend_path)
                
                # 品类分布图
                if category_stats is not None:
                    category_bar_path = os.path.join(self.output_dir, 'category_distribution.png')
                    self.visualizer.plot_category_distribution(category_stats, category_bar_path)
                    results['charts'].append(category_bar_path)
                    
                    category_pie_path = os.path.join(self.output_dir, 'category_pie.png')
                    self.visualizer.plot_sales_pie(category_stats, category_pie_path)
                    results['charts'].append(category_pie_path)
            
            results['success'] = True
            logger.info("数据分析流程执行完成")
            
        except Exception as e:
            results['error'] = str(e)
            logger.error(f"数据分析流程执行失败: {str(e)}")
            raise
        
        return results


# 示例用法
if __name__ == '__main__':
    # 创建示例数据
    np.random.seed(42)
    sample_data = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=1000, freq='D'),
        'category': np.random.choice(['电子产品', '服装', '食品', '家居', '图书'], 1000),
        'unit_price': np.random.normal(100, 50, 1000),
        'quantity': np.random.randint(1, 10, 1000),
        'discount': np.random.uniform(0.8, 1.0, 1000)
    })
    sample_data['total_amount'] = sample_data['unit_price'] * sample_data['quantity'] * sample_data['discount']
    
    # 添加一些异常值用于测试
    sample_data.loc[0:5, 'unit_price'] = 9999  # 单价异常值
    sample_data.loc[10:12, 'quantity'] = 1000   # 数量异常值
    
    # 自定义配置
    viz_config = VisualizationConfig(
        font_family='SimHei',
        figsize_default=(14, 7),
        bar_color='#3498DB'
    )
    
    outlier_config = OutlierConfig(
        iqr_multiplier=1.5,
        columns_to_check={
            'unit_price': {'method': 'iqr', 'description': '单价'},
            'total_amount': {'method': 'iqr', 'description': '总价'},
            'quantity': {'method': 'iqr', 'description': '数量'},
            'discount': {'method': 'bound', 'lower': 0, 'upper': 1, 'description': '折扣率'}
        }
    )
    
    # 执行分析流程
    pipeline = SalesAnalysisPipeline(
        output_dir='./sales_output',
        viz_config=viz_config,
        outlier_config=outlier_config
    )
    
    try:
        results = pipeline.run(sample_data)
        
        print("\n" + "="*50)
        print("分析结果汇总")
        print("="*50)
        
        if results['success']:
            print("\n【基础统计】")
            print(results['statistics']['basic'])
            
            print("\n【月度统计】")
            print(results['statistics']['monthly'])
            
            if 'category' in results['statistics']:
                print("\n【品类统计】")
                print(results['statistics']['category'])
            
            print("\n【导出文件】")
            for f in results['exported_files']:
                print(f"  - {f}")
            
            print("\n【生成图表】")
            for c in results['charts']:
                print(f"  - {c}")
        
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
