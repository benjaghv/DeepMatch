import Groq from 'groq';

describe('Groq Service Integration', () => {
  let groqInstance: any;
  let mockCreate: jest.Mock;

  beforeEach(() => {
    jest.clearAllMocks();
    mockCreate = jest.fn();
    groqInstance = new Groq({ apiKey: process.env.GROQ_API_KEY! });
    groqInstance.chat.completions.create = mockCreate;
  });

  it('should initialize Groq client with API key', () => {
    expect(groqInstance).toBeDefined();
    expect(Groq).toHaveBeenCalledWith({ apiKey: 'test-api-key' });
  });

  it('should make chat completion request with correct parameters', async () => {
    const mockResponse = {
      choices: [
        {
          message: {
            content: JSON.stringify({
              analysis: {
                skills: [{ name: 'JavaScript', level: 'Avanzado' }],
                experience: [{ position: 'Developer', company: 'Test Corp', duration: '2 años' }],
                education: [{ degree: 'Computer Science', institution: 'Test University', year: '2022' }]
              },
              job_recommendations: [
                {
                  title: 'Senior Developer',
                  company: 'Tech Corp',
                  location: 'Remote',
                  match_percentage: 95
                }
              ]
            })
          }
        }
      ]
    };

    mockCreate.mockResolvedValue(mockResponse);

    const result = await groqInstance.chat.completions.create({
      messages: [
        { role: 'system', content: 'Test prompt' },
        { role: 'user', content: 'Test CV content' }
      ],
      model: 'mixtral-8x7b-32768',
      temperature: 0.3,
      max_tokens: 4000
    });

    expect(result).toEqual(mockResponse);
    expect(mockCreate).toHaveBeenCalledWith({
      messages: expect.any(Array),
      model: 'mixtral-8x7b-32768',
      temperature: 0.3,
      max_tokens: 4000
    });
  });

  it('should handle API errors gracefully', async () => {
    mockCreate.mockRejectedValue(new Error('API Error'));

    await expect(groqInstance.chat.completions.create({
      messages: [],
      model: 'mixtral-8x7b-32768'
    })).rejects.toThrow('API Error');
  });
}); 