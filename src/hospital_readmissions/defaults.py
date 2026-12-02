SYNTHETIC_SOURCE = "anikannal/cms-synthetic-data"
SYNTHETIC_PATH = "DE1_0_2008_to_2010_Inpatient_Claims_Sample_1.csv"
# The 5 DE-SynPUF files the cleaning pipeline (synpuf.py) uses
SYNTHETIC_FILES = {
    "bene_2008": "DE1_0_2008_Beneficiary_Summary_File_Sample_1.csv",
    "bene_2009": "DE1_0_2009_Beneficiary_Summary_File_Sample_1.csv",
    "bene_2010": "DE1_0_2010_Beneficiary_Summary_File_Sample_1.csv",
    "inpatient": "DE1_0_2008_to_2010_Inpatient_Claims_Sample_1.csv",
    "outpatient": "DE1_0_2008_to_2010_Outpatient_Claims_Sample_1.csv",
}

UCI_SOURCE = 296
UCI_PATH = ["data", "original"]

HDHI_SOURCE = "ashishsahani/hospital-admissions-data"
HDHI_PATH = "HDHI Admission data.csv"
