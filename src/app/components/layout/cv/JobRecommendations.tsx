'use client';

import React from 'react';
import { JobRecommendation } from '../../../types';

interface JobRecommendationsProps {
  jobs: JobRecommendation[];
}

export const JobRecommendations = ({ jobs }: JobRecommendationsProps) => {
  return (
    <div className="md:col-span-7 space-y-6">
      <h2 className="text-2xl font-bold text-gray-800">
        Trabajos Recomendados
      </h2>
      
      <div className="space-y-4">
        {jobs.map((job, index) => (
          <div 
            key={index}
            className="bg-white rounded-lg shadow-sm p-6 hover:shadow-md transition-shadow"
          >
            <div className="flex justify-between items-start mb-4">
              <div>
                <h3 className="text-xl font-semibold text-gray-800">
                  {job.title}
                </h3>
                <p className="text-gray-600">{job.company}</p>
              </div>
              <span className="px-3 py-1 bg-green-100 text-green-700 rounded-full text-sm">
                {job.match_percentage}% match
              </span>
            </div>
            
            <div className="flex items-center text-gray-500">
              <svg 
                className="w-4 h-4 mr-2" 
                fill="none" 
                stroke="currentColor" 
                viewBox="0 0 24 24"
              >
                <path 
                  strokeLinecap="round" 
                  strokeLinejoin="round" 
                  strokeWidth={2} 
                  d="M17.657 16.657L13.414 20.9a1.998 1.998 0 01-2.827 0l-4.244-4.243a8 8 0 1111.314 0z" 
                />
                <path 
                  strokeLinecap="round" 
                  strokeLinejoin="round" 
                  strokeWidth={2} 
                  d="M15 11a3 3 0 11-6 0 3 3 0 016 0z" 
                />
              </svg>
              {job.location}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};