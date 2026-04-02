import sys

def replace_tabs_with_spaces(filename):
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
        # 将所有制表符替换为4个空格
        new_content = content.replace('\t', '    ')
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"✅ 已成功处理文件：{filename}")
        print("⚠️  注意：此脚本将所有 \\t 替换为4个空格。字符串内部的制表符也可能被替换，但通常不影响语法。")
    except Exception as e:
        print(f"❌ 处理文件时出错：{e}")
        sys.exit(1)

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("用法: python fix_indent.py <文件名>")
        sys.exit(1)
    replace_tabs_with_spaces(sys.argv[1])