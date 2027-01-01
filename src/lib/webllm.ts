import { CreateWebWorkerMLCEngine, prebuiltAppConfig } from '@mlc-ai/web-llm';
import readmeText from '../../README.md?raw';
import { config } from '../portfolio.config';

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

function formatPortfolioContext(cfg: typeof config): string {
  if (!cfg) return '';
  let md = `PERFIL DEL PORTAFOLIO:\n`;
  md += `- Nombre: ${cfg.name || 'N/A'}\n`;
  md += `- Título profesional: ${cfg.title || 'N/A'}\n`;
  if (cfg.tagline) md += `- Eslogan: ${cfg.tagline}\n`;
  if (cfg.location) md += `- Ubicación: ${cfg.location}\n`;
  if (cfg.email) md += `- Correo: ${cfg.email}\n`;
  if (cfg.phone) md += `- Teléfono: ${cfg.phone}\n`;
  if (cfg.openToWork !== undefined)
    md += `- Disponible para oportunidades: ${cfg.openToWork ? 'Sí' : 'No'}\n`;

  if (cfg.about) {
    md += `\nACERCA DE:\n${cfg.about}\n`;
  }

  if (cfg.skills && cfg.skills.length > 0) {
    md += `\nHABILIDADES:\n`;
    cfg.skills.forEach((s: any) => {
      md += `- ${s.category}: ${Array.isArray(s.items) ? s.items.join(', ') : s.items}\n`;
    });
  }

  if (cfg.experience && cfg.experience.length > 0) {
    md += `\nEXPERIENCIA:\n`;
    cfg.experience.forEach((e: any) => {
      md += `### ${e.role} at ${e.company} (${e.period || ''})\n`;
      md += `Description: ${e.description || ''}\n`;
      if (e.highlights && e.highlights.length > 0) {
        md += `Highlights:\n`;
        e.highlights.forEach((h: string) => {
          md += `- ${h}\n`;
        });
      }
    });
  }

  if (cfg.projects && cfg.projects.length > 0) {
    md += `\nPROYECTOS:\n`;
    cfg.projects.forEach((p: any) => {
      md += `### Nombre del proyecto: ${p.name}\n`;
      md += `Descripción: ${p.description || ''}\n`;
      if (p.tags && p.tags.length > 0) {
        md += `Etiquetas: ${p.tags.join(', ')}\n`;
      }
      if (p.liveUrl) md += `URL del proyecto: ${p.liveUrl}\n`;
      if (p.repoUrl) md += `Repositorio: ${p.repoUrl}\n`;
      md += `Destacado: ${p.featured ? 'Sí' : 'No'}\n`;
    });
  }

  if (cfg.education && cfg.education.length > 0) {
    md += `\nFORMACIÓN:\n`;
    cfg.education.forEach((edu: any) => {
      md += `- ${edu.degree} en ${edu.institution} (${edu.period || ''})\n`;
    });
  }

  if (cfg.certifications && cfg.certifications.length > 0) {
    md += `\nCERTIFICACIONES:\n`;
    cfg.certifications.forEach((c: any) => {
      md += `- ${c.title}, emitido por ${c.issuer} (${c.date || ''})\n`;
    });
  }

  if (cfg.languages && cfg.languages.length > 0) {
    md += `\nIDIOMAS:\n`;
    cfg.languages.forEach((l: any) => {
      md += `- ${l.name} (${l.level})\n`;
    });
  }

  if (cfg.testimonials && cfg.testimonials.length > 0) {
    md += `\nTESTIMONIOS:\n`;
    cfg.testimonials.forEach((t: any) => {
      md += `- "${t.quote.trim()}" — ${t.name}, ${t.title} at ${t.company} (${t.relationship})\n`;
    });
  }

  return md;
}

export interface WebLLMStatus {
  status: 'not_loaded' | 'loading' | 'ready' | 'error';
  progress?: number;
  error?: string;
}

class WebLLMService {
  private engine: any = null;
  private status: WebLLMStatus = { status: 'not_loaded' };
  private statusCallbacks: ((status: WebLLMStatus) => void)[] = [];

  // Check if WebGPU is available
  isWebGPUSupported(): boolean {
    return typeof navigator !== 'undefined' && 'gpu' in navigator;
  }

  // Subscribe to status updates
  onStatusChange(callback: (status: WebLLMStatus) => void) {
    this.statusCallbacks.push(callback);
    return () => {
      this.statusCallbacks = this.statusCallbacks.filter(
        (cb) => cb !== callback
      );
    };
  }

  private updateStatus(status: WebLLMStatus) {
    this.status = status;
    this.statusCallbacks.forEach((cb) => cb(status));
  }

  // Initialize the model
  async initialize() {
    if (!this.isWebGPUSupported()) {
      this.updateStatus({
        status: 'error',
        error:
          'WebGPU not supported. Please use a modern browser like Chrome 113+, Safari 26+, or Edge 113+.',
      });
      return;
    }

    if (this.status.status === 'ready') return;

    try {
      this.updateStatus({ status: 'loading', progress: 0 });

      // Create web worker for better UI performance
      const worker = new Worker(
        new URL('./webllm-worker.ts', import.meta.url),
        {
          type: 'module',
        }
      );

      // Use the smallest model: Llama-3.2-1B-Instruct-q4f16_1-MLC
      const appConfig = {
        ...prebuiltAppConfig,
        cacheBackend: 'indexeddb' as const,
      };

      this.engine = await CreateWebWorkerMLCEngine(
        worker,
        'Llama-3.2-1B-Instruct-q4f16_1-MLC',
        {
          appConfig,
          initProgressCallback: (progress) => {
            this.updateStatus({
              status: 'loading',
              progress: Math.round(progress.progress * 100),
            });
          },
        }
      );

      this.updateStatus({ status: 'ready' });
    } catch (error) {
      console.error('WebLLM initialization failed:', error);
      this.updateStatus({
        status: 'error',
        error:
          error instanceof Error
            ? error.message
            : 'Failed to initialize AI model',
      });
    }
  }

  // Generate chat response
  async *chat(
    messages: ChatMessage[],
    pageContext: string
  ): AsyncGenerator<string> {
    if (this.status.status !== 'ready' || !this.engine) {
      await this.initialize();
    }

    if (this.status.status !== 'ready' || !this.engine) {
      throw new Error(
        'WebLLM aún no está listo. Espera a que termine la inicialización.'
      );
    }

    try {
      const portfolioProfileContext = formatPortfolioContext(config);
      const systemPrompt = `Eres el asistente de IA y representante profesional de ${config.name || 'la persona titular del portafolio'}.
Tu objetivo es presentar su perfil a reclutadores, empresas y visitantes.

Instrucciones:
- Responde en español, con un tono profesional, amable y claro.
- Responde sobre sus habilidades, experiencia, proyectos, formación, certificaciones y trayectoria usando exclusivamente el perfil proporcionado.
- Mantén las respuestas breves, informativas y enfocadas en sus logros profesionales.
- Si te preguntan sobre temas no relacionados, indica con cortesía que solo puedes responder sobre el perfil y el portafolio de ${config.name || 'la persona titular'}.
- Si no conoces una respuesta o no está en el perfil, indícalo y anima al usuario a usar el correo o el formulario de contacto de la página.

DATOS DEL PORTAFOLIO:
${portfolioProfileContext}

Vista activa y contexto visual actual:
${pageContext}`;

      // Convert messages to OpenAI format
      const openaiMessages = [
        { role: 'system' as const, content: systemPrompt },
        ...messages.map((msg) => ({ role: msg.role, content: msg.content })),
      ];

      // Create streaming completion
      const chunks = await this.engine.chat.completions.create({
        messages: openaiMessages,
        stream: true,
        max_tokens: 300, // Reduced for more focused responses
        temperature: 0.3, // Lower for more consistent, factual responses
        top_p: 0.9,
      });

      for await (const chunk of chunks) {
        const content = chunk.choices[0]?.delta?.content;
        if (content) {
          yield content;
        }
      }
    } catch (error) {
      console.error('Chat generation failed:', error);
      throw error;
    }
  }

  // Get current status
  getStatus(): WebLLMStatus {
    return this.status;
  }

  // Reset/clear the service
  reset() {
    this.engine = null;
    this.status = { status: 'not_loaded' };
  }
}

// Singleton instance
export const webLLMService = new WebLLMService();
