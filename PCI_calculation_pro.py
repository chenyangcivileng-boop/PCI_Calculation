import os
import glob
import pandas as pd
import numpy as np
from scipy.interpolate import interp1d
import itertools

# ==========================================
# 步骤 1：全自动曲线库加载 (同时支持 DV 和 CDV)
# ==========================================
CURVE_FOLDER = 'C:\\Users\\YANG\'s MSI\\Desktop\\PINNs小尝试\\curve_data\\' 

# 分别建立单项扣分(DV)和修正扣分(CDV)的插值器字典
dv_interpolators = {}
cdv_interpolators = {}

if not os.path.exists(CURVE_FOLDER):
    print(f"⚠️ 警告: 未找到曲线文件夹 '{CURVE_FOLDER}'。")
else:
    csv_files = glob.glob(os.path.join(CURVE_FOLDER, '*.csv'))
    print(f"正在从 '{CURVE_FOLDER}' 加载图表数据...")
    
    for file_path in csv_files:
        base_name = os.path.splitext(os.path.basename(file_path))[0]
        try:
            df_curve = pd.read_csv(file_path, header=None, names=['x', 'y'])
            df_curve = df_curve.sort_values(by='x') # 强制X轴递增以防取点手抖
            
            # 生成插值函数
            func = interp1d(
                df_curve['x'], 
                df_curve['y'], 
                kind='linear', 
                fill_value="extrapolate", 
                bounds_error=False
            )
            
            # 智能分发：如果文件名以 CDV 开头，放进 CDV 字典；否则放进 DV 字典
            if base_name.startswith('CDV_q'):
                # 提取 q 的数字，比如从 'CDV_q2' 提取整数 2
                q_value = int(base_name.replace('CDV_q', ''))
                cdv_interpolators[q_value] = func
                print(f"  [√] 加载 CDV 修正曲线: q={q_value}")
            else:
                dv_interpolators[base_name] = func
                print(f"  [√] 加载 DV 扣分曲线: {base_name}")
                
        except Exception as e:
            print(f"  [X] 读取文件 {os.path.basename(file_path)} 时出错: {e}")

print("---------- 曲线库初始化完成 ----------\n")


# ==========================================
# 步骤 2：核心计算函数库 (仅展示需要替换的部分)
# ==========================================

def get_dv(distress_key, density):
    """查表获取单个病害的初始扣分值 (DV)"""
    if density <= 0:
        return 0.0
    if distress_key in dv_interpolators:
        dv = dv_interpolators[distress_key](density)
        return float(np.clip(dv, 0, 100))
    else:
        print(f"严重错误: 缺失 {distress_key} 的 DV 曲线文件 (例如 {distress_key}.csv)")
        # 如果找不到曲线，这里暂时返回0，实际使用中最好有日志记录
        return 0.0

def get_cdv(tdv, q):
    """
    严格遵循 ASTM D6433 的多重病害修正扣分算法
    """
    # 规则 1：如果没有大于2.0的病害，或者只有1个，CDV = TDV
    if q <= 1:
        return float(np.clip(tdv, 0, 100))
    
    # 规则 2：规范中 q 值通常有一根最高曲线（假设为6）。如果当前 q > 6，则采用最高曲线 q=6
    # 您需要根据您实际点出的最大 q 曲线动态调整
    max_q_in_dict = max(cdv_interpolators.keys()) if cdv_interpolators else 2
    actual_q = min(q, max_q_in_dict)
    
    # 规则 3：执行查表插值
    if actual_q in cdv_interpolators:
        cdv = cdv_interpolators[actual_q](tdv)
        # 兜底校验：CDV不应超过100，也不应小于单次最大病害(实际由于TDV>=HDV，这层由逻辑保证)
        return float(np.clip(cdv, 0, 100))
    else:
        print(f"严重错误: 缺失 q={actual_q} 的 CDV 曲线文件 (例如 CDV_q2.csv)")
        # 降级处理：退回到 q=1 的情况
        return float(np.clip(tdv, 0, 100))


def compute_single_pci_from_dict(distress_dict, area):
    """
    【新增的核心算分器】
    输入：一份特定的病害清单字典 (例如 {'GATOR_CRACK_L': 10, 'LONG_CRACK_H': 5})
    输出：该清单计算出的 PCI 值
    """
    dv_list = []
    for distress_key, quantity in distress_dict.items():
        if quantity > 0:
            # 计算密度并查 DV
            density = (quantity / area) * 100
            dv = get_dv(distress_key, density)
            if dv > 0:
                dv_list.append(dv)
                
    if not dv_list:
        return 100.0 # 没病害，满分
        
    dv_list.sort(reverse=True)
    hdv = dv_list[0]
    m = 1 + (9/98) * (100 - hdv)
    m = min(m, 10.0)
    
    m_int = int(np.floor(m))
    m_frac = m - m_int
    valid_dvs = dv_list[:m_int]
    if m_int < len(dv_list) and m_frac > 0:
        valid_dvs.append(dv_list[m_int] * m_frac)
        
    max_cdv = 0.0
    current_dvs = valid_dvs.copy()
    
    while True:
        q = sum(1 for v in current_dvs if v > 2.0)
        tdv = sum(current_dvs)
        
        if q <= 1:
            cdv = get_cdv(tdv, 1)
            max_cdv = max(max_cdv, cdv)
            break
            
        cdv = get_cdv(tdv, q)
        max_cdv = max(max_cdv, cdv)
        
        min_over_2_idx = -1
        min_over_2_val = float('inf')
        for i, val in enumerate(current_dvs):
            if 2.0 < val < min_over_2_val:
                min_over_2_val = val
                min_over_2_idx = i
                
        if min_over_2_idx != -1:
            current_dvs[min_over_2_idx] = 2.0
        else:
            break

    return 100.0 - max_cdv


def calculate_sample_unit_pci(row):
    """
    【升级版的行处理函数：支持 9.6.2 多重严重度验算】
    """
    area = row['SECTION_LENGTH'] * row['SURVEY_WIDTH']
    if area <= 0:
        return np.nan
        
    # 1. 按“病害种类(Base Name)”对列名进行分组提取
    # 例如将 GATOR_CRACK_L 和 GATOR_CRACK_H 归为 GATOR_CRACK 这一组
    distress_groups = {}
    
    for distress_key in dv_interpolators.keys():
        col_name = distress_key  # 根据您上一轮的修复，列名直接对应文件名
        
        if col_name in row and not pd.isna(row[col_name]):
            q = float(row[col_name])
            if q > 0:
                # 识别严重等级和基础名称
                if distress_key.endswith('_L'):
                    base, sev = distress_key[:-2], 'L'
                elif distress_key.endswith('_M'):
                    base, sev = distress_key[:-2], 'M'
                elif distress_key.endswith('_H'):
                    base, sev = distress_key[:-2], 'H'
                else:
                    base, sev = distress_key, 'NONE' # 不分严重度的病害
                    
                if base not in distress_groups:
                    distress_groups[base] = {'L': 0, 'M': 0, 'H': 0, 'NONE': 0}
                distress_groups[base][sev] += q
                
    if not distress_groups:
        return 100.0
        
    # 2. 为每种病害生成所有符合规范的“合并验算假设”
    all_base_alts = []
    
    for base, severities in distress_groups.items():
        alts = []
        L, M, H, NONE = severities['L'], severities['M'], severities['H'], severities['NONE']
        
        # 假设 0：真实情况（不合并）
        actual = {}
        if L > 0: actual[f"{base}_L"] = L
        if M > 0: actual[f"{base}_M"] = M
        if H > 0: actual[f"{base}_H"] = H
        if NONE > 0: actual[base] = NONE
        alts.append(actual)
        
        # 如果存在多个严重度，生成 ASTM 规定的合并假设
        count_sevs = sum(1 for x in [L, M, H] if x > 0)
        if count_sevs > 1:
            if L > 0 and M > 0 and H > 0:
                # L并入M
                alts.append({f"{base}_M": L + M, f"{base}_H": H})
                # 全并入H
                alts.append({f"{base}_H": L + M + H})
            elif L > 0 and M > 0 and H == 0:
                alts.append({f"{base}_M": L + M})
            elif L > 0 and H > 0 and M == 0:
                alts.append({f"{base}_H": L + H})
            elif M > 0 and H > 0 and L == 0:
                alts.append({f"{base}_H": M + H})
                
        all_base_alts.append(alts)
        
    # 3. 笛卡尔积排列组合（当有多种病害都需要验算时，覆盖所有可能）
    combinations = list(itertools.product(*all_base_alts))
    
    # 4. 遍历所有组合，算出各自的 PCI，取最大值！
    max_pci = 0.0
    for combo in combinations:
        # 将当前的组合打平合并成一个一维字典
        merged_distresses = {}
        for d in combo:
            merged_distresses.update(d)
            
        # 投喂给核心算分器
        current_pci = compute_single_pci_from_dict(merged_distresses, area)
        if current_pci > max_pci:
            max_pci = current_pci
            
    return np.round(max_pci, 1)


# ==========================================
# 步骤 3：数据读取与批量处理接口
# ==========================================
def process_ltpp_data(input_excel_path, output_excel_path):
    """主流水线：读取数据 -> 批量计算 -> 导出结果"""
    print(f"正在读取数据: {input_excel_path}")
    df = pd.read_excel(input_excel_path)
    
    # 逐行应用 PCI 计算函数
    print("正在计算 PCI，请稍候...")
    df['PCI_Score'] = df.apply(calculate_sample_unit_pci, axis=1)
    
    # 添加评价等级 (Condition Rating)
    conditions = [
        (df['PCI_Score'] >= 86),
        (df['PCI_Score'] >= 71) & (df['PCI_Score'] < 86),
        (df['PCI_Score'] >= 56) & (df['PCI_Score'] < 71),
        (df['PCI_Score'] >= 41) & (df['PCI_Score'] < 56),
        (df['PCI_Score'] >= 26) & (df['PCI_Score'] < 41),
        (df['PCI_Score'] >= 11) & (df['PCI_Score'] < 26),
        (df['PCI_Score'] >= 0) & (df['PCI_Score'] < 11)
    ]
    choices = ['Good', 'Satisfactory', 'Fair', 'Poor', 'Very Poor', 'Serious', 'Failed']
    df['Condition_Rating'] = np.select(conditions, choices, default='Unknown')
    
    # 保存结果
    df.to_excel(output_excel_path, index=False)
    print(f"计算完成！结果已保存至: {output_excel_path}")

# ==========================================
# 运行演示（请将其替换为您电脑上的真实文件路径）
# ==========================================
if __name__ == "__main__":
    # 假设您准备好的数据叫 input_data.xlsx
    process_ltpp_data('C:\\Users\\YANG\'s MSI\\Desktop\\PINNs小尝试\\test0324.xlsx', 'C:\\Users\\YANG\'s MSI\\Desktop\\PINNs小尝试\\PCI_results.xlsx')
    print("代码环境准备就绪。")
