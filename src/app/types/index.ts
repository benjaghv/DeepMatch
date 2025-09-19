export interface Skill {
  name: string;
  level: string;
}

export interface Experience {
  position: string;
  company: string;
  duration: string;
}

export interface Education {
  degree: string;
  institution: string;
  year: string;
}

export interface JobRecommendation {
  title: string;
  company: string;
  location: string;
  match_percentage: number;
}

export interface CVAnalysisData {
  skills: Skill[];
  experience: Experience[];
  education: Education[];
}

export interface AnalysisResult {
  analysis: CVAnalysisData;
  job_recommendations: JobRecommendation[];
}