import re
import tkinter as tk
from tkinter import messagebox
from typing import List, Dict, Tuple
import traceback

# 尝试导入美化库
try:
    import ttkbootstrap as ttk
    from ttkbootstrap.constants import *
    from ttkbootstrap.scrolled import ScrolledText

    THEME_AVAILABLE = True
except ImportError:
    import tkinter.ttk as ttk
    from tkinter import scrolledtext

    ScrolledText = scrolledtext.ScrolledText
    THEME_AVAILABLE = False


class SQLToGoGenerator:
    """核心逻辑类"""

    def __init__(self):
        pass  # 逻辑与之前保持一致，为节省篇幅略去重复定义，下文直接调用逻辑

    def parse_sql_fields(self, sql: str) -> List[Dict]:
        fields = []
        sql = ' '.join(sql.split())
        field_section_match = re.search(r'CREATE TABLE[^(]*\((.*)\)[^)]*', sql, re.DOTALL | re.IGNORECASE)
        if not field_section_match: return fields
        field_section = field_section_match.group(1)

        # 简单分割逻辑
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
        if current_field: field_definitions.append(''.join(current_field).strip())

        for field_def in field_definitions:
            if not field_def.strip() or any(
                    k in field_def.upper() for k in ['PRIMARY KEY', 'KEY', 'UNIQUE', 'CONSTRAINT']):
                continue
            field_name_match = re.match(r'^[`"\']?([^`"\',\s]+)[`"\']?', field_def)
            if not field_name_match: continue
            field_name = field_name_match.group(1)

            type_match = re.search(r'^\s*[`"\']?[^`"\',\s]+[`"\']?\s+([a-zA-Z]+)', field_def)
            field_type = type_match.group(1) if type_match else 'varchar'

            comment_match = re.search(r"COMMENT\s+['\"]([^'\"]+)['\"]", field_def, re.IGNORECASE)
            comment = comment_match.group(1) if comment_match else field_name

            is_time_type = any(time_type in field_type.lower() for time_type in ['timestamp', 'datetime', 'date'])
            fields.append({'name': field_name, 'type': field_type, 'comment': comment, 'is_time_type': is_time_type})
        return fields

    def extract_table_name(self, sql: str) -> Tuple[str, str]:
        table_match = re.search(r'CREATE TABLE\s+(?:IF NOT EXISTS\s+)?[`"\']?([^`"\'\s(]+)[`"\']?', sql, re.IGNORECASE)
        table_name = table_match.group(1) if table_match else "UnknownTable"
        camel_table_name = ''.join([word.capitalize() for word in table_name.split('_')])
        comment_match = re.search(r"COMMENT\s*=\s*['\"]([^'\"]+)['\"]", sql, re.IGNORECASE)
        table_comment = comment_match.group(1) if comment_match else table_name
        return camel_table_name, table_comment

    def map_sql_type_to_go(self, sql_type: str) -> str:
        sql_type = sql_type.lower()
        if 'int' in sql_type:
            return 'int64'
        elif any(x in sql_type for x in ['char', 'text']):
            return 'string'
        elif any(x in sql_type for x in ['time', 'date']):
            return 'time.Time'
        elif 'float' in sql_type or 'double' in sql_type:
            return 'float64'
        elif 'bool' in sql_type:
            return 'bool'
        return 'interface{}'

    def build_prompt(self, sql: str, fields: List[Dict], selected_fields: List[str],
                     query_types: Dict[str, List[str]], table_name: str, table_comment: str) -> str:
        field_descs = []
        for field in fields:
            if field['name'] in selected_fields:
                go_type = self.map_sql_type_to_go(field['type'])
                desc = f"- {field['name']} ({field['type']} -> {go_type}): {field['comment']}"
                if field['name'] in query_types:
                    desc += f" [查询要求: {', '.join(query_types[field['name']])}]"
                field_descs.append(desc)

        prompt = f"""你是一个高级Go语言后端工程师。请根据以下SQL建表语句和需求，生成符合GORM规范的Data层和VO层代码。

### 表信息
表名(Struct): {table_name}
注释: {table_comment}

### 字段及需求
{chr(10).join(field_descs)}

### 代码生成要求
1. **Data层 (package data)**:
   - 结构体 `{table_name}Data`，包含 `optionDB` 方法。
   - 实现基础CRUD (Insert, Update, Delete, GetOne, GetList, Count)。
   - **关键**: 根据上述字段的[查询要求]生成对应的Option方法 (WithId, WithNameLike 等)。
   - 使用 `github.com/pkg/errors` 处理错误。

2. **VO层 (package vo)**:
   - 结构体 `{table_name}Meta`。
   - JSON Tag 使用下划线命名。
   - 时间类型在VO中统一转为 string 格式。

### 输出格式
请直接输出代码，不要包裹在Markdown代码块中，先输出 package data 内容，然后使用分割线 "=====VO_LAYER=====" 隔开，再输出 package vo 内容。如果不方便，请确保两段代码分别以 package data 和 package vo 开头。
"""
        return prompt


class ModernGUI:
    def __init__(self):
        if THEME_AVAILABLE:
            self.root = ttk.Window(themename="cosmo")
        else:
            self.root = tk.Tk()

        self.root.title("Go Model Agent - SQL 智能解析与生成")
        self.root.geometry("1200x800")

        self.generator = SQLToGoGenerator()
        self.field_vars = {}
        self.query_vars = {}
        self.parsed_fields = []

        self.setup_ui()

    def setup_ui(self):
        """构建现代化UI布局 (布局修复版)"""
        main_paned = ttk.Panedwindow(self.root, orient=HORIZONTAL)
        main_paned.pack(fill=BOTH, expand=True, padx=10, pady=10)

        # === 左侧：配置区 (35%) ===
        left_frame = ttk.Frame(main_paned)
        main_paned.add(left_frame, weight=4)

        # 1. SQL 输入区 (放置在顶部)
        sql_group = ttk.Labelframe(left_frame, text=" 原始 SQL 定义 ", padding=10)
        sql_group.pack(side=TOP, fill=X, pady=(0, 10))  # 只填充X，不展开

        self.sql_text = ScrolledText(sql_group, height=8, font=("Consolas", 9))
        self.sql_text.pack(fill=BOTH, expand=True)
        # 默认SQL
        default_sql = """CREATE TABLE `users` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT COMMENT '用户ID',
  `username` varchar(50) NOT NULL COMMENT '用户名',
  `age` int(11) DEFAULT NULL COMMENT '年龄',
  `created_at` datetime DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (`id`)
) COMMENT='用户表';"""
        self.sql_text.insert("1.0", default_sql)

        # 按钮栏 (紧接SQL下方)
        action_bar = ttk.Frame(left_frame)
        action_bar.pack(side=TOP, fill=X, pady=5)
        ttk.Button(action_bar, text="🔍 1. 解析字段结构", style="info.TButton", command=self.parse_sql).pack(side=LEFT,
                                                                                                       fill=X,
                                                                                                       expand=True,
                                                                                                       padx=2)
        ttk.Button(action_bar, text="🗑️ 清空", style="secondary.Outline.TButton", command=self.clear_all).pack(
            side=RIGHT, padx=2)

        # 【关键修复】: 2. 生成按钮 (先放置在底部，防止被中间列表挤出去)
        gen_btn = ttk.Button(left_frame, text="🚀 2. 生成 Agent 指令 (Prompt)", style="primary.TButton",
                             command=self.generate_prompt_action)
        gen_btn.pack(side=BOTTOM, fill=X, pady=10, ipady=5)

        # 3. 字段配置区 (放置在中间，填充剩余所有空间)
        config_group = ttk.Labelframe(left_frame, text=" 字段与查询配置 ", padding=10)
        config_group.pack(side=TOP, fill=BOTH, expand=True)  # expand=True 占据剩余空间

        self.fields_canvas = tk.Canvas(config_group, highlightthickness=0)
        scrollbar = ttk.Scrollbar(config_group, orient="vertical", command=self.fields_canvas.yview)
        self.fields_inner_frame = ttk.Frame(self.fields_canvas)

        self.fields_inner_frame.bind(
            "<Configure>",
            lambda e: self.fields_canvas.configure(scrollregion=self.fields_canvas.bbox("all"))
        )
        self.fields_canvas.create_window((0, 0), window=self.fields_inner_frame, anchor="nw")
        self.fields_canvas.configure(yscrollcommand=scrollbar.set)

        self.fields_canvas.pack(side=LEFT, fill=BOTH, expand=True)
        scrollbar.pack(side=RIGHT, fill=Y)

        # === 右侧：结果展示区 (65%) ===
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=6)

        # 工具栏
        tool_frame = ttk.Frame(right_frame)
        tool_frame.pack(fill=X, pady=(0, 10))
        ttk.Label(tool_frame, text="代码生成结果", font=("微软雅黑", 12, "bold")).pack(side=LEFT)
        import_btn = ttk.Button(tool_frame, text="📥 3. 智能导入模型结果", style="success.TButton",
                                command=self.open_smart_import_window)
        import_btn.pack(side=RIGHT)

        # 选项卡
        self.notebook = ttk.Notebook(right_frame)
        self.notebook.pack(fill=BOTH, expand=True)

        self.data_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.data_tab, text="  Data 层 (CRUD)  ")
        self.data_text = ScrolledText(self.data_tab, font=("Consolas", 10))
        self.data_text.pack(fill=BOTH, expand=True)

        self.vo_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.vo_tab, text="  VO 层 (Meta)  ")
        self.vo_text = ScrolledText(self.vo_tab, font=("Consolas", 10))
        self.vo_text.pack(fill=BOTH, expand=True)

    def parse_sql(self):
        sql = self.sql_text.get("1.0", tk.END).strip()
        if not sql: return False
        try:
            self.parsed_fields = self.generator.parse_sql_fields(sql)
            self.refresh_field_config_ui()
            return True
        except Exception as e:
            messagebox.showerror("解析错误", str(e))
            return False

    def refresh_field_config_ui(self):
        for widget in self.fields_inner_frame.winfo_children():
            widget.destroy()
        self.field_vars = {}
        self.query_vars = {}
        headers = ["字段名", "类型", "生成VO", "等值", "IN", "模糊", "范围"]
        for col, text in enumerate(headers):
            ttk.Label(self.fields_inner_frame, text=text, font=("微软雅黑", 9, "bold")).grid(row=0, column=col, padx=5,
                                                                                         pady=5)
        for idx, field in enumerate(self.parsed_fields):
            row = idx + 1
            name = field['name']
            ttk.Label(self.fields_inner_frame, text=name).grid(row=row, column=0, padx=5, sticky="w")
            ttk.Label(self.fields_inner_frame, text=field['type'], foreground="gray").grid(row=row, column=1, padx=5)
            fv = tk.BooleanVar(value=True)
            self.field_vars[name] = fv
            ttk.Checkbutton(self.fields_inner_frame, variable=fv).grid(row=row, column=2)
            q_vars = {}
            q_vars['equal'] = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.fields_inner_frame, variable=q_vars['equal']).grid(row=row, column=3)
            q_vars['in'] = tk.BooleanVar(value=False)
            ttk.Checkbutton(self.fields_inner_frame, variable=q_vars['in']).grid(row=row, column=4)
            q_vars['like'] = tk.BooleanVar(value=False)
            if 'char' in field['type'] or 'text' in field['type']:
                ttk.Checkbutton(self.fields_inner_frame, variable=q_vars['like']).grid(row=row, column=5)
            q_vars['range'] = tk.BooleanVar(value=False)
            if field['is_time_type'] or 'int' in field['type']:
                ttk.Checkbutton(self.fields_inner_frame, variable=q_vars['range']).grid(row=row, column=6)
            self.query_vars[name] = q_vars

    def generate_prompt_action(self):
        """生成Prompt (增加自动解析逻辑，防止用户忘记点解析)"""
        # 如果没有解析过，尝试自动解析
        if not self.parsed_fields:
            success = self.parse_sql()
            if not success:
                messagebox.showwarning("提示", "请先输入有效的 SQL 语句并解析")
                return
            # 自动解析后，默认全选，刷新UI
            if not self.parsed_fields:
                messagebox.showwarning("提示", "未识别到任何字段")
                return

        # 收集配置
        selected_fields = [k for k, v in self.field_vars.items() if v.get()]
        query_types = {}
        for fname, q_dict in self.query_vars.items():
            if fname not in selected_fields: continue
            active_q = [q for q, val in q_dict.items() if val.get()]
            if active_q: query_types[fname] = active_q

        sql = self.sql_text.get("1.0", tk.END)
        table_name, table_comment = self.generator.extract_table_name(sql)
        prompt = self.generator.build_prompt(sql, self.parsed_fields, selected_fields, query_types, table_name,
                                             table_comment)

        # 弹窗显示
        self.show_prompt_dialog(prompt)

    def show_prompt_dialog(self, prompt):
        """显示 Prompt 并提供一键复制"""
        top = ttk.Toplevel(self.root)
        top.title("🚀 Agent 指令已生成")
        top.geometry("600x450")

        # 强制弹窗置顶
        top.transient(self.root)
        top.grab_set()

        lbl = ttk.Label(top, text="以下为prompt template自动构建的指令", font=("微软雅黑", 10, "bold"))
        lbl.pack(padx=10, pady=(10, 5), anchor="w")

        txt = ScrolledText(top, height=15)
        txt.pack(fill=BOTH, expand=True, padx=10)
        txt.insert("1.0", prompt)

        # 按钮区
        btn_frame = ttk.Frame(top)
        btn_frame.pack(fill=X, pady=10)

        def copy_and_close():
            self.root.clipboard_clear()
            self.root.clipboard_append(prompt)
            messagebox.showinfo("✅ 已复制", "Prompt 已复制到剪贴板！\n请去浏览器粘贴。")
            top.destroy()

        ttk.Button(btn_frame, text="📋 一键复制并关闭", style="primary.TButton", command=copy_and_close).pack(pady=5, ipadx=10)

    def open_smart_import_window(self):
        """智能导入窗口（修复按钮消失问题 + 增加Ctrl+Enter快捷键）"""
        top = ttk.Toplevel(self.root)
        top.title("智能代码导入")
        top.geometry("700x500")
        top.transient(self.root)  # 保持在主窗口上方

        # 1. 顶部提示
        ttk.Label(top, text="请粘贴大模型回复 (Ctrl+V)，然后点击底部按钮或按 Ctrl+Enter:",
                  font=("微软雅黑", 10, "bold")).pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)

        # 2. 底部按钮区域 (关键：先pack底部，保证不被挤掉)
        btn_frame = ttk.Frame(top, padding=10)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X)

        # 定义处理函数
        def process_import(event=None):  # 允许接收事件参数
            raw_text = paste_area.get("1.0", tk.END)
            if len(raw_text.strip()) < 5:
                messagebox.showwarning("提示", "内容太短，请粘贴完整代码", parent=top)
                return

            data_lines = []
            vo_lines = []
            current_section = None

            # 解析逻辑
            lines = raw_text.split('\n')
            for line in lines:
                clean_line = line.strip()
                # 关键词识别
                if clean_line.startswith("package data"):
                    current_section = "data"
                elif clean_line.startswith("package vo"):
                    current_section = "vo"
                # 兼容 Prompt 中的分隔符
                elif "=====VO_LAYER=====" in clean_line:
                    current_section = "vo"
                    continue
                # 跳过 Markdown 标记
                elif clean_line.startswith("```"):
                    continue

                if current_section == "data":
                    data_lines.append(line)
                elif current_section == "vo":
                    vo_lines.append(line)

            data_code = "\n".join(data_lines)
            vo_code = "\n".join(vo_lines)

            # 兜底：如果没识别出分层，但有内容，全放进Data层让用户自己剪切
            if not data_code and not vo_code:
                data_code = raw_text

                # 填入主界面
            self.data_text.delete("1.0", tk.END)
            self.data_text.insert("1.0", data_code)
            self.vo_text.delete("1.0", tk.END)
            self.vo_text.insert("1.0", vo_code)

            top.destroy()
            messagebox.showinfo("完成", "✅ 代码已自动解析并填入主界面！")

        # 按钮主体
        action_btn = ttk.Button(btn_frame, text="✨ 解析并填入系统 (Ctrl+Enter)", style="success.TButton",
                                command=process_import)
        action_btn.pack(fill=tk.X, ipady=5)

        # 3. 中间文本框 (最后pack，填充剩余空间)
        paste_area = ScrolledText(top)
        paste_area.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10)
        paste_area.focus_set()  # 自动聚焦

        # 绑定快捷键 Ctrl+Enter
        top.bind('<Control-Return>', process_import)
    def clear_all(self):
        self.sql_text.delete("1.0", tk.END)
        self.data_text.delete("1.0", tk.END)
        self.vo_text.delete("1.0", tk.END)
        self.parsed_fields = []
        for widget in self.fields_inner_frame.winfo_children():
            widget.destroy()


if __name__ == "__main__":
    app = ModernGUI()
    app.root.mainloop()