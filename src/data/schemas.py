import pandera as pa
from pandera.typing import Series

class JobCorpusSchema(pa.DataFrameModel):
    job_id: Series[str] = pa.Field(unique=True, coerce=True)
    title: Series[str] = pa.Field(nullable=False)
    company: Series[str] = pa.Field(nullable=True)
    location: Series[str] = pa.Field(nullable=False)
    skills: Series[str] = pa.Field(nullable=False)  # Comma-separated list
    description: Series[str] = pa.Field(nullable=False)
    min_experience: Series[float] = pa.Field(ge=0, le=50, coerce=True)
    max_experience: Series[float] = pa.Field(ge=0, le=50, coerce=True)
    salary_low: Series[float] = pa.Field(nullable=True, ge=0)
    salary_high: Series[float] = pa.Field(nullable=True, ge=0)

    @pa.dataframe_check
    def check_exp_range(cls, df) -> Series[bool]:
        return df["min_experience"] <= df["max_experience"]

class ResumeCorpusSchema(pa.DataFrameModel):
    resume_id: Series[str] = pa.Field(unique=True, coerce=True)
    category: Series[str] = pa.Field(nullable=False)
    raw_text: Series[str] = pa.Field(nullable=False)
    skills: Series[str] = pa.Field(nullable=True) # Comma-separated list
    experience_years: Series[float] = pa.Field(ge=0, le=50, coerce=True)
    education_level: Series[int] = pa.Field(ge=0, le=4, coerce=True) # Ordinal encoding: 0=None, 1=Bachelors, 2=Masters, 3=PhD
