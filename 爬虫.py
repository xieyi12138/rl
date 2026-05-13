
import re
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, Listbox, MULTIPLE
from typing import List, Dict, Tuple
import traceback


class SQLToGoGenerator:
    def __init__(self):
        # ==================== 修复语法错误后的示例代码 ====================
        self.sample_code = '''package data

import (
    "context"
    "fmt"
    "time"
    "github.com/pkg/errors"
    "gorm.io/gorm"
    "your_project/model"
)

type Option func(*gorm.DB) *gorm.DB

type {TABLE_NAME}Data struct {
    DB *gorm.DB
}

func New{TABLE_NAME}Data(db *gorm.DB) *{TABLE_NAME}Data {
    return &{TABLE_NAME}Data{DB: db}
}

func (s *{TABLE_NAME}Data) optionDB(ctx context.Context, opts ...Option) *gorm.DB {
    // 修复：移除多余的空大括号
    db := s.DB.Table(model.{TABLE_NAME}Model.TableName()).WithContext(ctx)
    for _, opt := range opts {
        db = opt(db)
    }
    return db
}

// 字段查询方法示例（请替换为实际字段）
func (s *{TABLE_NAME}Data) WithId(id int64) Option {
    return func(db *gorm.DB) *gorm.DB {
        return db.Where("id = ?", id)
    }
}

// 基础CRUD方法
func (s *{TABLE_NAME}Data) Count(ctx context.Context, opts ...Option) (int64, error) {
    var count int64
    tx := s.optionDB(ctx, opts...).Count(&count)
    if tx.Error != nil {
        return 0, errors.Wrapf(tx.Error, "req: %+v", opts)
    }
    return count, nil
}

func (s *{TABLE_NAME}Data) GetOne(ctx context.Context, opts ...Option) (model.{TABLE_NAME}Model, error) {
    model := model.{TABLE_NAME}Model{}
    tx := s.optionDB(ctx, opts...).First(&model)
    if tx.Error != nil {
        if errors.Is(tx.Error, gorm.ErrRecordNotFound) {
            return model, nil
        }
        return model, errors.Wrapf(tx.Error, "req: %+v", opts)
    }
    return model, nil
}

func (s *{TABLE_NAME}Data) GetList(ctx context.Context, opts ...Option) ([]model.{TABLE_NAME}Model, error) {
    models := make([]model.{TABLE_NAME}Model, 0)
    tx := s.optionDB(ctx, opts...).Find(&models)
    if tx.Error != nil {
        return nil, errors.Wrapf(tx.Error, "req: %+v", opts)
    }
    return models, nil
}

func (s *{TABLE_NAME}Data) Insert(ctx context.Context, entity *model.{TABLE_NAME}Model) (int64, int64, error) {
    tx := s.optionDB(ctx).Create(&entity)
    if tx.Error != nil {
        return 0, 0, errors.Wrapf(tx.Error, "row: %+v", entity)
    }
    return tx.RowsAffected, entity.Id, nil
}

func (s *{TABLE_NAME}Data) Update(ctx context.Context, id int64, values interface{}) (int64, error) {
    tx := s.optionDB(ctx).Where("id = ?", id).Updates(values)
    if tx.Error != nil {
        return 0, errors.Wrapf(tx.Error, "id: %+v, req: %+v", id, values)
    }
    return tx.RowsAffected, nil
}

func (s *{TABLE_NAME}Data) Delete(ctx context.Context, id int64) (int64, error) {
    tx := s.optionDB(ctx).Where("id = ?", id).Delete(&model.{TABLE_NAME}Model{})
    if tx.Error != nil {
        return 0, errors.Wrapf(tx.Error, "id: %+v", id)
    }
    return tx.RowsAffected, nil
}'''

        self.sample_vo = '''package vo

// {TABLE_NAME}Meta {TABLE_COMMENT}
type {TABLE_NAME}Meta struct {
    // 请替换为实际字段
    Id        int64  `json:"id"`         // ID
    CreatedAt string `json:"created_at"` // 创建时间
}'''

    def parse_sql_fields(self, sql: str) -> List[Dict]:
        """解析SQL语句中的字段信息"""
        fields = []
        # 清理SQL，移除换行和多余空格
        sql = ' '.join(sql.split())

        # 提取字段定义部分（在括号内的内容）
        field_section_match = re.search(r'CREATE TABLE[^(]*\((.*)\)[^)]*', sql, re.DOTALL | re.IGNORECASE)
        if not field_section_match:
            return fields

        field_section = field_section_match.group(1)

        # 分割每个字段定义（处理引号内的逗号）
        field_definitions = []
        current_field = []
        in_quotes = False
        quote_char = None

        for char in field_section:
            if char in '\'"`' and (not in_quotes or char == quote_char):
                in_quotes = not in_quotes
                quote_char = char if in_quotes else None
            elif char == ',' and not in_quotes:
                field_definitions.append(''.join(current_field).strip())
                current_field = []
                continue
            current_field.append(char)

        if current_field:
            field_definitions.append(''.join(current_field).strip())

        # 解析每个字段
        for field_def in field_definitions:
            # 跳过主键约束等其他定义
            if not field_def.strip() or field_def.upper().startswith('PRIMARY KEY') or field_def.upper().startswith(
                    'KEY') or field_def.upper().startswith('UNIQUE'):
                continue

            # 提取字段名
            field_name_match = re.match(r'^[`"\']?([^`"\',\s]+)[`"\']?', field_def)
            if not field_name_match:
                continue

            field_name = field_name_match.group(1)

            # 提取类型
            type_match = re.search(r'^\s*[`"\']?[^`"\',\s]+[`"\']?\s+([a-zA-Z]+(?:\(\d+(?:,\d+)?\))?)', field_def)
            field_type = type_match.group(1) if type_match else 'varchar'

            # 提取注释
            comment_match = re.search(r"COMMENT\s+['\"]([^'\"]+)['\"]", field_def, re.IGNORECASE)
            comment = comment_match.group(1) if comment_match else field_name

            # 判断是否为时间类型
            is_time_type = any(time_type in field_type.lower() for time_type in ['timestamp', 'datetime', 'date'])

            fields.append({
                'name': field_name,
                'type': field_type,
                'comment': comment,
                'is_time_type': is_time_type
            })

        return fields

    def extract_table_name(self, sql: str) -> Tuple[str, str]:
        """提取表名和注释（优化：驼峰命名转换）"""
        # 提取表名
        table_match = re.search(r'CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[`"\']?([^`"\'\s(]+)[`"\']?', sql, re.IGNORECASE)
        table_name = table_match.group(1) if table_match else "UnknownTable"

        # 表名转驼峰（用于Go结构体命名）
        camel_table_name = ''.join([word.capitalize() for word in table_name.split('_')])

        # 提取表注释
        comment_match = re.search(r"COMMENT\s*=\s*['\"]([^'\"]+)['\"]", sql, re.IGNORECASE)
        table_comment = comment_match.group(1) if comment_match else table_name

        return camel_table_name, table_comment

    def build_prompt(self, sql: str, fields: List[Dict], selected_fields: List[str],
                     query_types: Dict[str, List[str]], table_name: str, table_comment: str) -> str:
        """构建Prompt（仅后台打印，界面不显示）"""
        # 构建字段描述
        field_descriptions = []
        for field in fields:
            if field['name'] in selected_fields:
                # Go类型映射
                go_type = self.map_sql_type_to_go(field['type'])
                field_desc = f"- 字段名：{field['name']} | SQL类型：{field['type']} | Go类型：{go_type} | 注释：{field['comment']}"
                if field['name'] in query_types:
                    queries = ", ".join(query_types[field['name']])
                    field_desc += f" | 查询类型：{queries}"
                field_descriptions.append(field_desc)

        fields_str = "\n".join(field_descriptions)

        # 修复：占位符错误（移除未定义的field变量引用）
        prompt = f"""### 任务
根据SQL表结构生成Go语言的data层和vo层代码，基于GORM框架。

### 表信息
- 表名（驼峰）：{table_name}
- 表注释：{table_comment}

### 字段信息
{fields_str}

### 生成要求
1. Data层：
   - 包名：data
   - 结构体名：{table_name}Data
   - 包含optionDB方法、各字段的查询Option方法（按查询类型生成）
   - 包含Count、GetOne、GetList、Insert、Update、Delete基础CRUD方法
   - 错误处理使用github.com/pkg/errors包装
   - 导入必要包：context、fmt、time、gorm.io/gorm、github.com/pkg/errors、your_project/model

2. VO层：
   - 包名：vo
   - 结构体名：{table_name}Meta
   - 字段包含所有选中字段，添加json标签和注释
   - 时间类型字段转string类型，json标签为下划线格式

3. 命名规范：
   - 查询方法：WithXXX（等值）、WithXXXs（IN）、WithXXXKeyword（LIKE）、WithXXXRange（范围）（XXX为字段驼峰名）
   - 结构体字段名使用驼峰，数据库字段名使用下划线

### 输出格式
直接输出完整代码，先Data层（package data），后VO层（package vo），无需解释。"""

        return prompt

    def camel_case(self, s: str) -> str:
        """下划线转驼峰"""
        return ''.join(word.capitalize() for word in s.split('_'))

    def map_sql_type_to_go(self, sql_type: str) -> str:
        """SQL类型映射到Go类型"""
        sql_type = sql_type.lower()
        if 'int' in sql_type or 'bigint' in sql_type:
            return 'int64'
        elif 'varchar' in sql_type or 'char' in sql_type or 'text' in sql_type:
            return 'string'
        elif 'datetime' in sql_type or 'timestamp' in sql_type or 'date' in sql_type:
            return 'time.Time'
        elif 'float' in sql_type or 'double' in sql_type:
            return 'float64'
        elif 'bool' in sql_type:
            return 'bool'
        else:
            return 'interface{}'

    def generate_prompt(self, sql: str, field_selections: List[str], query_type_config: Dict) -> Tuple[str, str, str]:
        """仅生成Prompt（核心修改：移除API调用，只返回Prompt和基础代码模板）"""
        try:
            # 解析SQL
            fields = self.parse_sql_fields(sql)
            table_name, table_comment = self.extract_table_name(sql)

            if not fields:
                return "错误: 无法解析SQL字段", "", ""

            # 构建查询类型配置
            query_types = {}
            for field_name, types in query_type_config.items():
                if field_name in field_selections:
                    query_types[field_name] = types

            # 构建Prompt并打印到后台
            prompt = self.build_prompt(sql, fields, field_selections, query_types, table_name, table_comment)
            print(f"\n=== 生成的Prompt（可粘贴到DeepSeek）===\n{prompt}\n=== Prompt结束 ===\n")

            # 生成基础代码模板（兜底用）
            basic_data = self.generate_basic_data(table_name, fields, field_selections, query_types)
            basic_vo = self.generate_basic_vo(table_name, table_comment, fields, field_selections)

            return prompt, basic_data, basic_vo

        except Exception as e:
            error_detail = f"生成Prompt时出错：{str(e)}\n{traceback.format_exc()}"
            print(error_detail)
            return error_detail, "", ""

    def generate_basic_data(self, table_name: str, fields: List[Dict], selected_fields: List[str], query_types: Dict):
        """生成基础Data层代码（兜底）"""
        # 生成查询方法
        query_methods = []
        for field in fields:
            if field['name'] not in selected_fields:
                continue
            field_camel = self.camel_case(field['name'])
            go_type = self.map_sql_type_to_go(field['type'])

            # 等值查询
            if 'equal' in query_types.get(field['name'], []):
                query_methods.append(f"""
// With{field_camel} 根据{field['comment']}查询
func (s *{table_name}Data) With{field_camel}(value {go_type}) Option {{
    return func(db *gorm.DB) *gorm.DB {{
        return db.Where("{field['name']} = ?", value)
    }}
}}""")

            # IN查询
            if 'in' in query_types.get(field['name'], []):
                slice_type = f"[]{go_type}"
                query_methods.append(f"""
// With{field_camel}s 根据多个{field['comment']}查询
func (s *{table_name}Data) With{field_camel}s(values {slice_type}) Option {{
    return func(db *gorm.DB) *gorm.DB {{
        return db.Where("{field['name']} IN ?", values)
    }}
}}""")

            # LIKE查询
            if 'like' in query_types.get(field['name'], []):
                query_methods.append(f"""
// With{field_camel}Keyword 根据{field['comment']}关键字模糊查询
func (s *{table_name}Data) With{field_camel}Keyword(keyword string) Option {{
    return func(db *gorm.DB) *gorm.DB {{
        return db.Where("{field['name']} LIKE ?", fmt.Sprintf("%%%%%%s%%%%", keyword))
    }}
}}""")

            # 范围查询
            if 'range' in query_types.get(field['name'], []) and field['is_time_type']:
                query_methods.append(f"""
// With{field_camel}Range 根据{field['comment']}范围查询
func (s *{table_name}Data) With{field_camel}Range(start, end time.Time) Option {{
    return func(db *gorm.DB) *gorm.DB {{
        return db.Where("{field['name']} BETWEEN ? AND ?", start, end)
    }}
}}""")

        query_methods_str = "\n".join(query_methods)

        # 替换示例代码中的占位符
        data_code = self.sample_code.replace("{TABLE_NAME}", table_name)
        data_code = data_code.replace("// 字段查询方法示例（请替换为实际字段）", query_methods_str)

        return data_code

    def generate_basic_vo(self, table_name: str, table_comment: str, fields: List[Dict], selected_fields: List[str]):
        """生成基础VO层代码（兜底）"""
        # 生成VO字段
        vo_fields = []
        for field in fields:
            if field['name'] not in selected_fields:
                continue
            field_camel = self.camel_case(field['name'])
            # 时间类型转string
            go_type = "string" if field['is_time_type'] else self.map_sql_type_to_go(field['type'])
            vo_fields.append(f"""
    {field_camel} {go_type} `json:"{field['name']}"` // {field['comment']}""")

        vo_fields_str = "\n".join(vo_fields)

        # 修复：链式替换（原代码重复replace导致table_comment未生效）
        vo_code = self.sample_vo.replace("{TABLE_NAME}", table_name)
        vo_code = vo_code.replace("{TABLE_COMMENT}", table_comment)
        vo_code = vo_code.replace("// 请替换为实际字段", vo_fields_str)

        return vo_code


class SimpleGUI:
    def __init__(self):
        self.generator = SQLToGoGenerator()

        # 创建主窗口
        self.root = tk.Tk()
        self.root.title("SQL to Go代码生成器（DeepSeek版）")
        self.root.geometry("1000x700")

        # 设置样式
        self.setup_styles()

        # 创建界面
        self.create_widgets()

        # 查询类型配置存储
        self.field_query_types = {}

    def setup_styles(self):
        """设置样式"""
        style = ttk.Style()
        style.configure("Title.TLabel", font=("Arial", 14, "bold"))
        style.configure("Subtitle.TLabel", font=("Arial", 12, "bold"))

    def create_widgets(self):
        """创建界面组件（结果区支持粘贴）"""
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 配置主框架权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=2)
        main_frame.rowconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=0)
        main_frame.rowconfigure(3, weight=0)
        main_frame.rowconfigure(4, weight=0)

        # 标题
        title_label = ttk.Label(main_frame, text="SQL to Go代码生成器（DeepSeek版）", style="Title.TLabel")
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

        # SQL输入区域
        sql_frame = ttk.LabelFrame(main_frame, text="输入SQL语句", padding="5")
        sql_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        sql_frame.columnconfigure(0, weight=1)
        sql_frame.rowconfigure(0, weight=1)

        self.sql_text = scrolledtext.ScrolledText(sql_frame, width=40, height=10, wrap=tk.WORD)
        self.sql_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 默认SQL
        default_sql = """CREATE TABLE `users` (
`id` bigint(20) NOT NULL AUTO_INCREMENT COMMENT '用户ID',
`username` varchar(50) NOT NULL COMMENT '用户名',
`email` varchar(100) DEFAULT NULL COMMENT '邮箱',
`created_at` timestamp NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户表';"""

        self.sql_text.insert(1.0, default_sql)

        # 字段选择区域
        field_frame = ttk.LabelFrame(main_frame, text="选择要生成查询的字段", padding="5")
        field_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        field_frame.columnconfigure(0, weight=1)
        field_frame.rowconfigure(0, weight=1)

        self.field_listbox = Listbox(field_frame, selectmode=MULTIPLE, height=6)
        self.field_listbox.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 解析按钮
        parse_button = ttk.Button(field_frame, text="解析SQL字段", command=self.parse_sql_fields)
        parse_button.grid(row=1, column=0, pady=5)

        # 查询类型选择区域
        query_frame = ttk.LabelFrame(main_frame, text="字段查询类型配置", padding="5")
        query_frame.grid(row=3, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        query_frame.columnconfigure(0, weight=1)
        query_frame.rowconfigure(0, weight=1)

        # 添加滚动框架
        query_canvas = tk.Canvas(query_frame, height=150)
        query_scroll = ttk.Scrollbar(query_frame, orient="vertical", command=query_canvas.yview)
        self.query_type_frame = ttk.Frame(query_canvas)
        self.query_type_frame.bind("<Configure>",
                                   lambda e: query_canvas.configure(scrollregion=query_canvas.bbox("all")))
        query_canvas.create_window((0, 0), window=self.query_type_frame, anchor="nw")
        query_canvas.configure(yscrollcommand=query_scroll.set)

        query_canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        query_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))

        # 按钮区域
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, pady=10)

        # 修改：生成Prompt按钮（原生成代码按钮）
        generate_button = ttk.Button(button_frame, text="生成Prompt", command=self.generate_prompt)
        generate_button.grid(row=0, column=0, padx=5)

        clear_button = ttk.Button(button_frame, text="清空", command=self.clear_all)
        clear_button.grid(row=0, column=1, padx=5)

        # 结果区域（支持粘贴）
        result_frame = ttk.LabelFrame(main_frame, text="结果区（可粘贴DeepSeek返回的代码）", padding="5")
        result_frame.grid(row=1, column=1, rowspan=4, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(0, weight=1)

        # Notebook用于切换Data层和VO层代码
        self.notebook = ttk.Notebook(result_frame)
        self.notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Data层代码标签（设置为可编辑/粘贴）
        data_frame = ttk.Frame(self.notebook)
        self.notebook.add(data_frame, text="Data层")
        data_frame.columnconfigure(0, weight=1)
        data_frame.rowconfigure(0, weight=1)

        # 关键：设置state=normal确保可以粘贴
        self.data_text = scrolledtext.ScrolledText(data_frame, width=60, height=30, wrap=tk.NONE, state=tk.NORMAL)
        self.data_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # VO层代码标签（设置为可编辑/粘贴）
        vo_frame = ttk.Frame(self.notebook)
        self.notebook.add(vo_frame, text="VO层")
        vo_frame.columnconfigure(0, weight=1)
        vo_frame.rowconfigure(0, weight=1)

        self.vo_text = scrolledtext.ScrolledText(vo_frame, width=60, height=30, wrap=tk.NONE, state=tk.NORMAL)
        self.vo_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

    def parse_sql_fields(self):
        """解析SQL字段"""
        sql = self.sql_text.get(1.0, tk.END).strip()

        if not sql:
            messagebox.showwarning("警告", "请输入SQL语句")
            return

        try:
            fields = self.generator.parse_sql_fields(sql)

            if not fields:
                messagebox.showwarning("警告", "无法解析SQL字段")
                return

            # 清空列表框
            self.field_listbox.delete(0, tk.END)

            # 添加字段到列表框
            for field in fields:
                self.field_listbox.insert(tk.END, f"{field['name']} ({field['type']})")

            # 清空查询类型配置
            self.field_query_types = {}

            # 更新查询类型配置界面
            self.update_query_type_ui(fields)

            # 自动选中第一个字段
            if fields:
                self.field_listbox.selection_set(0)

        except Exception as e:
            messagebox.showerror("错误", f"解析SQL时出错: {str(e)}")

    def update_query_type_ui(self, fields):
        """更新查询类型配置界面"""
        # 清空现有组件
        for widget in self.query_type_frame.winfo_children():
            widget.destroy()

        # 查询类型选项
        query_options = ["等值查询", "IN查询", "LIKE查询", "范围查询"]

        # 为每个字段创建查询类型选择
        row = 0
        for field in fields:
            field_name = field['name']

            # 字段标签
            field_label = ttk.Label(self.query_type_frame, text=f"{field_name}:", width=15, anchor="w")
            field_label.grid(row=row, column=0, sticky=tk.W, padx=2, pady=2)

            # 查询类型变量
            var_dict = {}
            for i, option in enumerate(query_options):
                var = tk.BooleanVar(value=(i < 2))
                var_dict[option] = var

                # 复选框
                cb = ttk.Checkbutton(self.query_type_frame, text=option, variable=var)
                cb.grid(row=row, column=i + 1, sticky=tk.W, padx=2, pady=2)

            # 保存配置
            self.field_query_types[field_name] = var_dict
            row += 1

    def generate_prompt(self):
        """生成Prompt并打印到后台，提示用户粘贴到DeepSeek"""
        sql = self.sql_text.get(1.0, tk.END).strip()

        if not sql:
            messagebox.showwarning("警告", "请输入SQL语句")
            return

        # 获取选中的字段索引
        selected_indices = self.field_listbox.curselection()
        print(f"选中的索引: {selected_indices}")

        if not selected_indices:
            messagebox.showwarning("警告", "请选择要生成查询的字段")
            return

        # 获取选中的字段名
        selected_fields = []
        for idx in selected_indices:
            item_text = self.field_listbox.get(idx)
            field_match = re.match(r'^([^(\s]+)', item_text.strip())
            if field_match:
                field_name = field_match.group(1)
                selected_fields.append(field_name)
            else:
                messagebox.showwarning("警告", f"无法识别字段: {item_text}")
                return

        print(f"选中的字段名: {selected_fields}")

        # 构建查询类型配置
        query_type_config = {}
        for field_name, var_dict in self.field_query_types.items():
            if field_name in selected_fields:
                selected_types = []
                for query_type, var in var_dict.items():
                    if var.get():
                        if query_type == "等值查询":
                            selected_types.append("equal")
                        elif query_type == "IN查询":
                            selected_types.append("in")
                        elif query_type == "LIKE查询":
                            selected_types.append("like")
                        elif query_type == "范围查询":
                            selected_types.append("range")

                if selected_types:
                    query_type_config[field_name] = selected_types

        try:
            # 生成Prompt（仅打印到后台）
            prompt, basic_data, basic_vo = self.generator.generate_prompt(sql, selected_fields, query_type_config)

            # 清空结果区，提示用户操作
            self.data_text.delete(1.0, tk.END)
            self.vo_text.delete(1.0, tk.END)

            # 填充基础模板（可选）
            self.data_text.insert(1.0, basic_data)
            self.vo_text.insert(1.0, basic_vo)

            # 提示用户
            messagebox.showinfo("Prompt生成完成",
                                "✅ Prompt已生成并打印到控制台！\n\n请：\n1. 复制控制台中的Prompt\n2. 粘贴到DeepSeek中生成代码\n3. 将生成的代码粘贴到右侧结果区")

        except Exception as e:
            error_detail = f"生成Prompt失败: {str(e)}\n{traceback.format_exc()}"
            self.data_text.delete(1.0, tk.END)
            self.data_text.insert(1.0, error_detail)
            messagebox.showerror("错误", f"生成Prompt时出错: {str(e)}")

    def clear_all(self):
        """清空所有内容"""
        self.sql_text.delete(1.0, tk.END)
        self.field_listbox.delete(0, tk.END)
        self.data_text.delete(1.0, tk.END)
        self.vo_text.delete(1.0, tk.END)

        # 清空查询类型配置界面
        for widget in self.query_type_frame.winfo_children():
            widget.destroy()

        self.field_query_types = {}

    def run(self):
        """运行应用程序"""
        self.root.mainloop()


if __name__ == "__main__":
    print("启动SQL to Go代码生成器...")
    print("=" * 50 + " 提示 " + "=" * 50)
    print("1. 输入SQL后点击【解析SQL字段】")
    print("2. 选择字段和查询类型后点击【生成Prompt】")
    print("3. 控制台会输出Prompt，请复制到DeepSeek")
    print("4. 将DeepSeek返回的代码粘贴到右侧结果区")
    print("=" * 106 + "\n")
    app = SimpleGUI()
    app.run()


