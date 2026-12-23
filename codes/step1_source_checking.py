import re
import json
from pathlib import Path

# 加载内容，简单预处理
content = []
line_numbers = []
with open('resource/content.txt', 'r', encoding='utf-8') as source:
    for line_number, line in enumerate(source, 1):
        line = line.strip().replace('\u3000', ' ')
        if line == '':
            continue
        content.append(line)
        line_numbers.append(line_number)

# 拆分目录和正文
headings = [index for index, line in enumerate(content) if line == '第一编 总则']
if len(headings) < 2:
    raise ValueError('未找到正文起始标题：第一编 总则')
body_start = headings[1]
catalog = content[:body_start]
body = content[body_start:]
body_line_numbers = line_numbers[body_start:]

# 获取条款
pattern = re.compile(r'^第[零〇一二三四五六七八九十百千万两\d]+(分编|编|章|节|条)')
structure = []
levels = ('编', '分编', '章', '节')
fields = {'编': 'part', '分编': 'subpart', '章': 'chapter', '节': 'section'}
current = {fields[level]: None for level in levels}


def save_record(kind, position, text):
    if kind in levels:
        level_index = levels.index(kind)
        current[fields[kind]] = text
        for lower_level in levels[level_index + 1:]:
            current[fields[lower_level]] = None
    structure.append({
        'type': kind, 'position': position, 'text': text,
        **current,
        'article': pattern.match(text).group(0) if kind == '条' else None,
    })


multi_line = ''
position_start = None
match_type = None
for position, line in zip(body_line_numbers, body):
    match = pattern.match(line)
    if match:
        if multi_line:
            save_record(match_type, position_start, multi_line)
        multi_line = line
        position_start = position
        match_type = match.group(1)
    elif multi_line:
        multi_line += '\n' + line
    else:
        raise ValueError(f'原文件第 {position} 行无法归属：{line}')
if multi_line:
    save_record(match_type, position_start, multi_line)


# 检查解析结果；异常仅提示人工复核，不自动修改原文。
def chinese_number(value):
    digits = {'零': 0, '〇': 0, '一': 1, '二': 2, '两': 2, '三': 3,
              '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    units = {'十': 10, '百': 100, '千': 1000, '万': 10000}
    if value.isascii() and value.isdigit():
        return int(value)
    if not value or any(char not in digits and char not in units for char in value):
        raise ValueError(f'无法识别的数字：{value}')
    if all(char in digits for char in value):
        return int(''.join(str(digits[char]) for char in value))
    total = section = digit = 0
    for char in value:
        if char in digits:
            digit = digits[char]
        elif char == '万':
            total += (section + digit) * 10000
            section = digit = 0
        else:
            section += (digit or 1) * units[char]
            digit = 0
    return total + section + digit


def check_structure(records):
    articles = [item for item in records if item['type'] == '条']
    issues = []
    seen = {}
    previous = None
    for item in articles:
        label, position = item['article'], item['position']
        try:
            number = chinese_number(label[1:-1])
        except ValueError as exc:
            issues.append(f'原文件第 {position} 行：{exc}')
            continue
        if number in seen:
            issues.append(f'原文件第 {position} 行：{label}重复，首次出现在第 {seen[number]} 行')
        else:
            seen[number] = position
        if previous is not None and number != previous + 1:
            issues.append(f'原文件第 {position} 行：条号不连续，上一个为 {previous}，当前为 {number}')
        previous = number
        text = item['text'][len(label):].strip()
        if not text:
            issues.append(f'原文件第 {position} 行：{label}内容为空')
        elif len(text) < 10:
            issues.append(f'原文件第 {position} 行：{label}内容较短，请复核')
        if not item['part'] or not item['chapter']:
            issues.append(f'原文件第 {position} 行：{label}缺少编或章信息，请复核')
        if '\ufffd' in item['text']:
            issues.append(f'原文件第 {position} 行：{label}包含替换字符，请检查编码')
    if articles and seen:
        missing = sorted(set(range(1, max(seen) + 1)) - seen.keys())
        if missing:
            issues.append(f'缺失条号：{missing}')
    elif not articles:
        issues.append('未识别到条文')
    for item in records:
        if re.search(r'(?m)^附\s*则\s*$', item['text']):
            issues.append(f"原文件第 {item['position']} 行开始的记录包含附则标题，请检查是否被并入上一条")
    return {'records': len(records), 'articles': len(articles), 'issues': issues}


report = check_structure(structure)
print(f"结构记录：{report['records']} 条；法条：{report['articles']} 条；待复核：{len(report['issues'])} 项")
for issue in report['issues']:
    print('-', issue)


# 保存结果
output_path = Path('data/parsed_info/civil_code_structure.jsonl')
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open('w', encoding='utf-8') as output:
    for item in structure:
        output.write(json.dumps(item, ensure_ascii=False) + '\n')
print(f'已保存 {len(structure)} 条记录到 {output_path}')