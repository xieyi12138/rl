from graphviz import Digraph


def create_academic_flowchart():
    # 设置图表属性，A4 比例，300DPI，上下布局
    dot = Digraph(comment='SQL to Go Agent Workflow', format='png')
    dot.attr(rankdir='TB', size='8.27,11.69', dpi='300', ratio='fill')

    # 全局节点和连线样式（学术风格：极简、黑白/灰度）
    dot.attr('node', shape='box', style='rounded,filled', fillcolor='white',
             fontname='Helvetica', fontsize='12', penwidth='1.5')
    dot.attr('edge', fontname='Helvetica', fontsize='10', color='#333333', arrowsize='0.8')

    # === 1. 输入层 ===
    with dot.subgraph(name='cluster_input') as c:
        c.attr(label='Input Phase', style='dashed', color='grey')
        c.node('Start', 'Raw SQL DDL', shape='parallelogram', fillcolor='#E3F2FD')

    # === 2. 解析与配置层 ===
    with dot.subgraph(name='cluster_process') as c:
        c.attr(label='Preprocessing Module', style='dashed', color='grey')
        c.node('Parse', 'AST Parsing & \nField Extraction')
        c.node('Config', 'Query Strategy Configuration\n(Equal/IN/Like/Range)')
        c.node('Context', 'Context Building', shape='box')

    # === 3. 核心 Agent 层 ===
    with dot.subgraph(name='cluster_agent') as c:
        c.attr(label='Agent Core', style='bold', color='black')
        c.node('Prompt', 'Prompt Engineering\n(Template Construction)', style='filled', fillcolor='#F5F5F5')

        # 这里的 LLM 交互被描述为系统内部调用
        c.node('LLM', 'Large Language Model\n(Inference Engine)',
               shape='component', style='filled', fillcolor='#E8EAF6', penwidth='2.0')

    # === 4. 后处理层 ===
    with dot.subgraph(name='cluster_post') as c:
        c.attr(label='Post-processing Module', style='dashed', color='grey')
        c.node('Extract', 'Response Parsing\n& Segmentation')
        c.node('Format', 'GORM Standardization')

    # === 5. 输出层 ===
    with dot.subgraph(name='cluster_output') as c:
        c.attr(label='Output Phase', style='dashed', color='grey')
        c.node('DataLayer', 'Data Layer Code\n(CRUD/Options)', shape='note')
        c.node('VOLayer', 'VO Layer Code\n(Meta Structs)', shape='note')

    # === 定义连线 ===
    dot.edge('Start', 'Parse')
    dot.edge('Parse', 'Config', label=' Metadata')
    dot.edge('Config', 'Context', label=' Selected Fields')
    dot.edge('Context', 'Prompt', label=' Structured Context')

    # 核心交互（隐藏了粘贴过程，描述为直接调用）
    dot.edge('Prompt', 'LLM', label='  System Instruction')
    dot.edge('LLM', 'Extract', label='  Generated Token Stream')

    dot.edge('Extract', 'Format')
    dot.edge('Format', 'DataLayer')
    dot.edge('Format', 'VOLayer')

    # 保存并渲染
    output_path = 'agent_workflow_academic'
    dot.render(output_path, view=True)
    print(f"流程图已生成：{output_path}.png")


if __name__ == '__main__':
    create_academic_flowchart()