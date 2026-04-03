import re
def replace_marked_limits(text):
    pattern = r"(▲100字|▲200字|▲300字|▲400字|▲500字|▲600字|▲700字|▲800字|▲900字|▲1000字|▲1100字|▲1200字|▲1300字|▲1400字|△100字|△200字|△300字|△400字|△500字|△600字|△700字|△800字|△900字|△1000字|△1100字|△1200字|△1300字|△1400字|A100字|A200字|A300字|A400字|A500字|A600字|A700字|A800字|A900字|A1000字|A1100字|A1200字|A1300字|A1400字)"
    text = re.sub(pattern, '', text) 
    text = re.sub(r'\n{2,}', '\n', text)
    lines = text.splitlines()
    if lines:
        # 只处理第一行开头的数字+点+空格
        text = lines[0]
        text = re.sub(r'^\d+\.\s*', '', lines[0])
        # lines[0] = re.sub(r'<p>\s*\d+\.\s*</p>', '', lines[0], flags=re.IGNORECASE)
        new_pattern = r'<p>\s*\d+\.\s*.*?</p>'
        text = re.sub(new_pattern, '', text, flags=re.IGNORECASE)
        lines[0] = re.sub(r'^\n+', '', text)
    text = ''.join(lines)
    text = replace_spaces_in_prefix(text)
    return text

def replace_prefix(text: str,type = 1):
    # 1. 清除所有 HTML 标签
    text = re.sub(r'<[^>]+>', '', text)
    # 2. 使用正则表达式进行截断
    # 我们匹配最后一个“分”字括号及其之前的所有内容
    # 使用 re.S 确保 . 能匹配换行符（如果文本有多行）
    pattern = r'.*[\(（]\d+分[\)）]\s*'
    clean_text = re.sub(pattern, '', text, flags=re.S)
    # 3. 清理末尾可能存在的无关标点（如逗号）
    clean_text = clean_text.strip().lstrip('，').lstrip(',').replace(" ","")
    if type==2:
            # 2. 正则表达式说明：
        # [^\u4e00-\u9fa5a-zA-Z0-9] 意为：匹配所有不是汉字、不是英文字母、不是数字的字符
        clean_text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', '', clean_text)
    return clean_text


def replace_spaces_in_prefix(text: str, prefix_length: int = 15) -> str:
    """
    根据以下规则修改字符串前缀（N 个字符）：
    1. 特殊情况：如果整个字符串长度小于 20 且不包含空格，则在末尾添加换行符 (\n)。
    2. 如果前缀中不包含空格，则将前缀中第一个逗号或句号（中英文）替换为换行符 (\n)。
    3. 如果前缀中包含空格，则将前缀中的所有空格替换为换行符 (\n)。

    Args:
        text (str): 输入的字符串。
        prefix_length (int): 要处理的前缀长度（默认为 20）。

    Returns:
        str: 替换后的字符串。
    """
    # 条件1: 长度小于20
    text = text.replace("<p></p>","")
    is_short = len(text) < 20
    # 条件2: 不包含空格
    has_no_spaces = ' ' not in text
    
    # 优先处理整个文本都短且无空格的特殊情况
    if is_short and has_no_spaces:
        # 同时满足两个条件时，在末尾添加换行符
        return text + '\n'
    
    # 1. 确保要处理的长度不超过字符串本身的长度
    N = min(prefix_length, len(text))
    
    # 2. 提取前缀和后缀
    prefix = text[:N]
    suffix = text[N:]

    PUNCTUATION_CHARS = r".!?;\"'。！？；“”‘’"

    # 安全构造字符类（转义所有 regex 特殊符号）
    punct_class = re.escape(PUNCTUATION_CHARS)

    AUX_CLEANUP_PATTERN = rf"([^\s{punct_class}])\n(\S)"

    suffix = re.sub(AUX_CLEANUP_PATTERN, r"\1\2", suffix)
    # 检查前缀中是否不包含空格
    if (' ' not in prefix) and ("\n" not in prefix):
        match = re.search(r'([,.，。])', prefix)
        if match:
            # 找到第一个匹配的标点符号的索引和长度
            first_punct_index = match.start()
            punct_length = len(match.group(1))
            
            # 使用切片技术，确保只替换第一个找到的标点符号为换行符 (\n)
            modified_prefix = prefix[:first_punct_index] + '\n' + prefix[first_punct_index + punct_length:]
        else:
            # 前缀无空格也无标点，前缀保持不变
            modified_prefix = prefix
    else:
        # 3. 在前缀中执行替换操作：将所有空格替换为换行符
        modified_prefix = prefix.replace(' ', '\n')
    
    # 4. 拼接并返回结果
    result = modified_prefix + suffix
    
    return result


from typing import List, Tuple

def diff_ratio_by_alignment(
    s1: str,
    s2: str,
    min_match: int = 3
):
    """
    顺序不变字符对齐（LCS）
    - 若匹配字符数 < min_match，直接返回 1.0
    - 否则：只统计较短字符串中的差异比例
    """

    # 1. 确定短串 / 长串
    if len(s1) <= len(s2):
        short, long = s1, s2
        short_first = True
    else:
        short, long = s2, s1
        short_first = False

    m, n = len(short), len(long)

    if m == 0:
        return 0,0

    # 2. LCS DP
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m):
        for j in range(n):
            if short[i] == long[j]:
                dp[i + 1][j + 1] = dp[i][j] + 1
            else:
                dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])

    match_count = dp[m][n]

    # 3. 🚨 匹配不足，直接判为完全不一致
    if match_count < min_match:
        return 1.0, max(len(s1),len(s2))

    # 4. 回溯对齐
    alignment = []
    matched_short_indices = set()
    i, j = m, n

    while i > 0 and j > 0:
        if short[i - 1] == long[j - 1]:
            alignment.append((short[i - 1], long[j - 1]))
            matched_short_indices.add(i - 1)
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            alignment.append((short[i - 1], '-'))
            i -= 1
        else:
            alignment.append(('-', long[j - 1]))
            j -= 1

    while i > 0:
        alignment.append((short[i - 1], '-'))
        i -= 1
    while j > 0:
        alignment.append(('-', long[j - 1]))
        j -= 1

    alignment.reverse()

    # 5. 差异比例（只看短串）
    diff_count = m - len(matched_short_indices)
    diff_ratio = diff_count / m if m>0 else 1.0

    # 6. 若 short 不是 s1，交换对齐列
    if not short_first:
        alignment = [(b, a) for a, b in alignment]
    # 修改第 22 行
    return diff_ratio, diff_count