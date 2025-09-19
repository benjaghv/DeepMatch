declare module 'groq' {
  interface GroqConfig {
    apiKey: string;
  }

  interface Message {
    role: 'system' | 'user' | 'assistant';
    content: string;
  }

  interface CompletionChoice {
    message?: {
      content: string;
    };
  }

  interface CompletionResponse {
    choices: CompletionChoice[];
  }

  interface ChatCompletionOptions {
    messages: Message[];
    model: string;
    temperature?: number;
    max_tokens?: number;
  }

  interface ChatCompletions {
    create(options: ChatCompletionOptions): Promise<CompletionResponse>;
  }

  interface GroqInstance {
    chat: {
      completions: ChatCompletions;
    };
  }

  export default class Groq {
    constructor(config: GroqConfig);
    chat: {
      completions: ChatCompletions;
    };
  }
} 