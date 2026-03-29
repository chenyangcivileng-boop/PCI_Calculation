import os
import glob
import pandas as pd
import numpy as np
import itertools
from scipy.interpolate import interp1d

# ==========================================
# 步骤 1：全自动曲线库加载 (同时支持 DV 和 CDV)
# ==========================================
CURVE_FOLDER = r"C:\Users\YANG's MSI\Desktop\PINNs小尝试\curve_data\\" 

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
            
            # 智能分发
            if base_name.startswith('CDV_q'):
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
# 步骤 2：核心计算函数库
# ==========================================

def get_dv(distress_key, density):
    """查表获取单个病害的初始扣分值 (DV)"""
    if density <= 0:
        return 0.0
    if distress_key in dv_interpolators:
        dv = dv_interpolators[distress_key](density)
        return float(np.clip(dv, 0, 100))
    else:
        # 这里静默返回0，防止刷屏报错
        return 0.0

def get_cdv(tdv, q):
    """严格遵循 ASTM D6433 的多重病害修正扣分算法"""
    if q <= 1:
        return float(np.clip(tdv, 0, 100))
    
    max_q_in_dict = max(cdv_interpolators.keys()) if cdv_interpolators else 2
    actual_q = min(q, max_q_in_dict)
    
    if actual_q in cdv_interpolators:
        cdv = cdv_interpolators[actual_q](tdv)
        return float(np.clip(cdv, 0, 100))
    else:
        return float(np.clip(tdv, 0, 100))

def compute_single_pci_from_dict(distress_dict, area):
    """(新增模块) 根据一组确定的病害清单，走完一次完整的 PCI 迭代计算"""
    dv_list = []
    for distress_key, quantity in distress_dict.items():
        if quantity > 0:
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
    """支持 9.6.2 多重严重度验算的行计算主函数"""
    area = row['SECTION_LENGTH'] * row['SURVEY_WIDTH']
    if area <= 0 or pd.isna(area):
        return np.nan
        
    distress_groups = {}
    
    for distress_key in dv_interpolators.keys():
        col_name = distress_key  # 完美匹配文件名
        
        if col_name in row and not pd.isna(row[col_name]):
            q = float(row[col_name])
            if q > 0:
                if distress_key.endswith('_L'):
                    base, sev = distress_key[:-2], 'L'
                elif distress_key.endswith('_M'):
                    base, sev = distress_key[:-2], 'M'
                elif distress_key.endswith('_H'):
                    base, sev = distress_key[:-2], 'H'
                else:
                    base, sev = distress_key, 'NONE'
                    
                if base not in distress_groups:
                    distress_groups[base] = {'L': 0, 'M': 0, 'H': 0, 'NONE': 0}
                distress_groups[base][sev] += q
                
    if not distress_groups:
        return 100.0
        
    all_base_alts = []
    
    for base, severities in distress_groups.items():
        alts = []
        L, M, H, NONE = severities['L'], severities['M'], severities['H'], severities['NONE']
        
        # 真实情况
        actual = {}
        if L > 0: actual[f"{base}_L"] = L
        if M > 0: actual[f"{base}_M"] = M
        if H > 0: actual[f"{base}_H"] = H
        if NONE > 0: actual[base] = NONE
        alts.append(actual)
        
        # 多重严重度向下合并校验
        count_sevs = sum(1 for x in [L, M, H] if x > 0)
        if count_sevs > 1:
            if L > 0 and M > 0 and H > 0:
                alts.append({f"{base}_M": L + M, f"{base}_H": H})
                alts.append({f"{base}_H": L + M + H})
            elif L > 0 and M > 0 and H == 0:
                alts.append({f"{base}_M": L + M})
            elif L > 0 and H > 0 and M == 0:
                alts.append({f"{base}_H": L + H})
            elif M > 0 and H > 0 and L == 0:
                alts.append({f"{base}_H": M + H})
                
        all_base_alts.append(alts)
        
    combinations = list(itertools.product(*all_base_alts))
    
    max_pci = 0.0
    for combo in combinations:
        merged_distresses = {}
        for d in combo:
            merged_distresses.update(d)
        current_pci = compute_single_pci_from_dict(merged_distresses, area)
        if current_pci > max_pci:
            max_pci = current_pci
            
    return np.round(max_pci, 1)


# ==========================================
# 步骤 3：数据预处理与批量处理接口
# ==========================================

def preprocess_cracks(df):
    """
    【升级版预处理模块】
    清晰拆分纵向与横向裂缝，并严格按 ASTM 规范将它们合并为统一的 LONG_TRANS_CRACK 字段
    """
    print("正在分类合并纵向与横向裂缝数据...")
    
    def safe_sum(cols):
        valid_cols = [c for c in cols if c in df.columns]
        if valid_cols:
            return df[valid_cols].fillna(0).sum(axis=1)
        return 0

    # 1. 明确归类纵向裂缝 (Longitudinal)
    long_l = ['LONG_CRACK_WP_L_L', 'LONG_CRACK_WP_SEAL_L_L', 'LONG_CRACK_NWP_L_L', 'LONG_CRACK_NWP_SEAL_L_L']
    long_m = ['LONG_CRACK_WP_M_L', 'LONG_CRACK_WP_SEAL_M_L', 'LONG_CRACK_NWP_M_L', 'LONG_CRACK_NWP_SEAL_M_L']
    long_h = ['LONG_CRACK_WP_H_L', 'LONG_CRACK_WP_SEAL_H_L', 'LONG_CRACK_NWP_H_L', 'LONG_CRACK_NWP_SEAL_H_L']

    # 2. 明确归类横向裂缝 (Transverse)
    trans_l = ['TRANS_CRACK_L', 'TRANS_CRACK_SEAL_L']
    trans_m = ['TRANS_CRACK_M', 'TRANS_CRACK_SEAL_M']
    trans_h = ['TRANS_CRACK_H', 'TRANS_CRACK_SEAL_H']

    # 3. 按规范进行大一统合并 (生成全新的列名 LONG_TRANS_CRACK)
    df['LONG_TRANS_CRACK_L'] = safe_sum(long_l) + safe_sum(trans_l)
    df['LONG_TRANS_CRACK_M'] = safe_sum(long_m) + safe_sum(trans_m)
    df['LONG_TRANS_CRACK_H'] = safe_sum(long_h) + safe_sum(trans_h)
    
    return df


def process_ltpp_data(input_excel_path, output_excel_path):
    """主流水线"""
    print(f"正在读取数据: {input_excel_path}")
    df = pd.read_excel(input_excel_path)
    
    # -> 调用新增的预处理模块 <-
    df = preprocess_cracks(df)
    
    print("正在批量计算 PCI，请稍候...")
    df['PCI_Score'] = df.apply(calculate_sample_unit_pci, axis=1)
    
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
    
    df.to_excel(output_excel_path, index=False)
    print(f"计算完成！结果已保存至: {output_excel_path}")

# ==========================================
# 运行主程序
# ==========================================
if __name__ == "__main__":
    process_ltpp_data(
        r"C:\Users\YANG's MSI\Desktop\PINNs小尝试\test0324.xlsx", 
        r"C:\Users\YANG's MSI\Desktop\PINNs小尝试\PCI_results_ultra.xlsx"
    )
    print("全流程运行结束。")