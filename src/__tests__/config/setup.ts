// Mock environment variables
process.env.GROQ_API_KEY = 'test-api-key';
process.env.NEXT_PUBLIC_API_URL = 'http://localhost:3000';

// Mock pdf-parse
jest.mock('pdf-parse', () => ({
  __esModule: true,
  default: jest.fn().mockResolvedValue({ text: 'Mock CV content' })
}));

// Mock Groq
const mockGroqCreate = jest.fn();
jest.mock('groq', () => {
  return jest.fn().mockImplementation(() => ({
    chat: {
      completions: {
        create: mockGroqCreate
      }
    }
  }));
});

// Export the mock for use in tests
export { mockGroqCreate }; 