from RA_HVED import *
cfgs = {
    'U_HVEDNet3D': U_HVEDNet3D,
    'U_HVEDConvNet3D': U_HVEDConvNet3D,
    'U_HVEDConvXLSTMNet3D': U_HVEDConvXLSTMNet3D,
    'U_HVEDConvDuSFENet3D': U_HVEDConvDuSFENet3D,
    'U_HVEDConvDuSFESkrNet3D': U_HVEDConvDuSFESkrNet3D,
    'U_HVEDConvDuSFEmViLNet3D': U_HVEDConvDuSFEmViLNet3D,
    'U_HVEDConvDuSFEmViLNet3D_pretrain': U_HVEDConvDuSFEmViLNet3D,
    'U_HVEDConvDuSFEmViLSkrNet3D': U_HVEDConvDuSFEmViLSkrNet3D,
    'U_HVEDDuSFEmViLDFNet3D': U_HVEDConvDuSFEmViLSkrNet3D,
    'XLSTM_HVED': XLSTM_HVED,
    'XLSTM_HVED_woViL': XLSTM_HVED_woViL, 
    'XLSTM_HVED_woDuSFE': XLSTM_HVED_woDuSFE,
    'XLSTM_HVED_woSMVAE': XLSTM_HVED_woSMVAE,
    'XLSTM_HVED_missing1': XLSTM_HVED,
}


def find_model_using_name(model_name):
    if model_name not in cfgs:
        raise ValueError(f"Unavailable model {model_name!r}. Available: {sorted(cfgs)}")
    return cfgs[model_name]
