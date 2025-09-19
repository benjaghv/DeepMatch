'use client';
import React from 'react';
import { CVAnalysisData } from '../../../types';

interface CVAnalysisProps {
  analysis: CVAnalysisData;
}

export const CVAnalysis = ({ analysis }: CVAnalysisProps) => {
  return (
    <div className="md:col-span-5 space-y-6">
      <h2 className="text-2xl font-bold text-gray-800">Tu Perfil</h2>
      
      {/* Habilidades */}
      <div className="bg-white rounded-lg shadow-sm p-6 space-y-4">
        <h3 className="text-xl font-semibold text-gray-700">Habilidades</h3>
        <div className="flex flex-wrap gap-2">
          {analysis.skills.map((skill, index) => (
            <div key={index} className="px-3 py-1 bg-blue-100 text-blue-700 rounded-full text-sm flex items-center gap-2">
              <span>{skill.name}</span>
              <span className="text-xs bg-blue-200 px-2 py-0.5 rounded-full">
                {skill.level}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Experiencia */}
      <div className="bg-white rounded-lg shadow-sm p-6 space-y-4">
        <h3 className="text-xl font-semibold text-gray-700">Experiencia Laboral</h3>
        <div className="space-y-4">
          {analysis.experience.map((exp, index) => (
            <div key={index} className="border-b last:border-0 pb-4 last:pb-0">
              <h4 className="font-medium text-gray-800">{exp.position}</h4>
              <p className="text-gray-600">{exp.company}</p>
              <p className="text-gray-500 text-sm">{exp.duration}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Educación */}
      <div className="bg-white rounded-lg shadow-sm p-6 space-y-4">
        <h3 className="text-xl font-semibold text-gray-700">Educación</h3>
        <div className="space-y-4">
          {analysis.education.map((edu, index) => (
            <div key={index} className="border-b last:border-0 pb-4 last:pb-0">
              <h4 className="font-medium text-gray-800">{edu.degree}</h4>
              <p className="text-gray-600">{edu.institution}</p>
              <p className="text-gray-500 text-sm">{edu.year}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};