import modules.apply_alphas_v4 as all_alphas


SELECTED_ALPHAS = {
    'ABB': ['alpha_10', 'alpha_39', 'alpha_9', 'alpha_71', 'alpha_61'],
    'ACB': ['alpha_46', 'alpha_42', 'alpha_36', 'alpha_25', 'alpha_1'],
    'BAB': ['alpha_50', 'alpha_13', 'alpha_6', 'alpha_94', 'alpha_23'],
    'BID': ['alpha_57', 'alpha_18', 'alpha_15', 'alpha_96', 'alpha_38'],
    'BVB': ['alpha_27', 'alpha_43', 'alpha_6', 'alpha_78', 'alpha_73'],
    'CTG': ['alpha_4', 'alpha_1', 'alpha_88', 'alpha_6', 'alpha_85'],
    'EIB': ['alpha_99', 'alpha_94', 'alpha_5', 'alpha_63', 'alpha_86'],
    'HDB': ['alpha_50', 'alpha_72', 'alpha_85', 'alpha_76', 'alpha_31'],
    'KLB': ['alpha_46', 'alpha_90', 'alpha_65', 'alpha_3', 'alpha_97'],
    'LPB': ['alpha_60', 'alpha_33', 'alpha_62', 'alpha_98', 'alpha_24'],
    'MBB': ['alpha_29', 'alpha_86', 'alpha_41', 'alpha_36', 'alpha_47'],
    'MSB': ['alpha_32', 'alpha_65', 'alpha_36', 'alpha_45', 'alpha_69'],
    'NAB': ['alpha_95', 'alpha_43', 'alpha_33', 'alpha_49', 'alpha_4'],
    'OCB': ['alpha_45', 'alpha_21', 'alpha_29', 'alpha_48', 'alpha_40'],
    'PGB': ['alpha_5', 'alpha_75', 'alpha_41', 'alpha_6', 'alpha_97'],
    'SGB': ['alpha_100', 'alpha_83', 'alpha_75', 'alpha_45', 'alpha_32'],
    'SHB': ['alpha_37', 'alpha_71', 'alpha_33', 'alpha_49', 'alpha_68'],
    'SSB': ['alpha_28', 'alpha_91', 'alpha_19', 'alpha_2', 'alpha_41'],
    'STB': ['alpha_61', 'alpha_51', 'alpha_33', 'alpha_5', 'alpha_100'],
    'TCB': ['alpha_98', 'alpha_18', 'alpha_27', 'alpha_88', 'alpha_53'],
    'TPB': ['alpha_96', 'alpha_9', 'alpha_56', 'alpha_30', 'alpha_12'],
    'VBB': ['alpha_86', 'alpha_28', 'alpha_50', 'alpha_87', 'alpha_65'],
    'VCB': ['alpha_67', 'alpha_34', 'alpha_31', 'alpha_43', 'alpha_39'],
    'VIB': ['alpha_66', 'alpha_48', 'alpha_2', 'alpha_98', 'alpha_94'],
    'VPB': ['alpha_43', 'alpha_5', 'alpha_44', 'alpha_42', 'alpha_63'],
}


def _keep_selected_alphas(df, ticker):
    selected = set(SELECTED_ALPHAS[ticker])
    unused = [
        column
        for column in df.columns
        if column.startswith('alpha_') and column not in selected
    ]
    return df.drop(columns=unused)


def apply_alphas_ABB(df):
    df = all_alphas.apply_alphas_ABB(df)
    return _keep_selected_alphas(df, 'ABB')


def apply_alphas_ACB(df):
    df = all_alphas.apply_alphas_ACB(df)
    return _keep_selected_alphas(df, 'ACB')


def apply_alphas_BAB(df):
    df = all_alphas.apply_alphas_BAB(df)
    return _keep_selected_alphas(df, 'BAB')


def apply_alphas_BID(df):
    df = all_alphas.apply_alphas_BID(df)
    return _keep_selected_alphas(df, 'BID')


def apply_alphas_BVB(df):
    df = all_alphas.apply_alphas_BVB(df)
    return _keep_selected_alphas(df, 'BVB')


def apply_alphas_CTG(df):
    df = all_alphas.apply_alphas_CTG(df)
    return _keep_selected_alphas(df, 'CTG')


def apply_alphas_EIB(df):
    df = all_alphas.apply_alphas_EIB(df)
    return _keep_selected_alphas(df, 'EIB')


def apply_alphas_HDB(df):
    df = all_alphas.apply_alphas_HDB(df)
    return _keep_selected_alphas(df, 'HDB')


def apply_alphas_KLB(df):
    df = all_alphas.apply_alphas_KLB(df)
    return _keep_selected_alphas(df, 'KLB')


def apply_alphas_LPB(df):
    df = all_alphas.apply_alphas_LPB(df)
    return _keep_selected_alphas(df, 'LPB')


def apply_alphas_MBB(df):
    df = all_alphas.apply_alphas_MBB(df)
    return _keep_selected_alphas(df, 'MBB')


def apply_alphas_MSB(df):
    df = all_alphas.apply_alphas_MSB(df)
    return _keep_selected_alphas(df, 'MSB')


def apply_alphas_NAB(df):
    df = all_alphas.apply_alphas_NAB(df)
    return _keep_selected_alphas(df, 'NAB')


def apply_alphas_OCB(df):
    df = all_alphas.apply_alphas_OCB(df)
    return _keep_selected_alphas(df, 'OCB')


def apply_alphas_PGB(df):
    df = all_alphas.apply_alphas_PGB(df)
    return _keep_selected_alphas(df, 'PGB')


def apply_alphas_SGB(df):
    df = all_alphas.apply_alphas_SGB(df)
    return _keep_selected_alphas(df, 'SGB')


def apply_alphas_SHB(df):
    df = all_alphas.apply_alphas_SHB(df)
    return _keep_selected_alphas(df, 'SHB')


def apply_alphas_SSB(df):
    df = all_alphas.apply_alphas_SSB(df)
    return _keep_selected_alphas(df, 'SSB')


def apply_alphas_STB(df):
    df = all_alphas.apply_alphas_STB(df)
    return _keep_selected_alphas(df, 'STB')


def apply_alphas_TCB(df):
    df = all_alphas.apply_alphas_TCB(df)
    return _keep_selected_alphas(df, 'TCB')


def apply_alphas_TPB(df):
    df = all_alphas.apply_alphas_TPB(df)
    return _keep_selected_alphas(df, 'TPB')


def apply_alphas_VBB(df):
    df = all_alphas.apply_alphas_VBB(df)
    return _keep_selected_alphas(df, 'VBB')


def apply_alphas_VCB(df):
    df = all_alphas.apply_alphas_VCB(df)
    return _keep_selected_alphas(df, 'VCB')


def apply_alphas_VIB(df):
    df = all_alphas.apply_alphas_VIB(df)
    return _keep_selected_alphas(df, 'VIB')


def apply_alphas_VPB(df):
    df = all_alphas.apply_alphas_VPB(df)
    return _keep_selected_alphas(df, 'VPB')


ALPHA_FUNCTIONS = {
    'ABB': apply_alphas_ABB,
    'ACB': apply_alphas_ACB,
    'BAB': apply_alphas_BAB,
    'BID': apply_alphas_BID,
    'BVB': apply_alphas_BVB,
    'CTG': apply_alphas_CTG,
    'EIB': apply_alphas_EIB,
    'HDB': apply_alphas_HDB,
    'KLB': apply_alphas_KLB,
    'LPB': apply_alphas_LPB,
    'MBB': apply_alphas_MBB,
    'MSB': apply_alphas_MSB,
    'NAB': apply_alphas_NAB,
    'OCB': apply_alphas_OCB,
    'PGB': apply_alphas_PGB,
    'SGB': apply_alphas_SGB,
    'SHB': apply_alphas_SHB,
    'SSB': apply_alphas_SSB,
    'STB': apply_alphas_STB,
    'TCB': apply_alphas_TCB,
    'TPB': apply_alphas_TPB,
    'VBB': apply_alphas_VBB,
    'VCB': apply_alphas_VCB,
    'VIB': apply_alphas_VIB,
    'VPB': apply_alphas_VPB,
}


def apply_alphas_company(df, ticker):
    if ticker in ALPHA_FUNCTIONS:
        return ALPHA_FUNCTIONS[ticker](df)
    print(f'No alpha function defined for {ticker}. Returning original DataFrame.')
    return df
