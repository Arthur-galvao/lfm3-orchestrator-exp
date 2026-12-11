# Teste sintético de estresse

`eval_stress_perturb.jsonl` é um conjunto sintético PT-BR criado por `scripts/build_stress_l4.py`. São 30 pedidos-base, com três formas superficiais cada: abreviação, erros de digitação, ou ambas, em conjunto com ordem embaralhada dos quatro papéis do roster ID. As 90 linhas não são 90 famílias independentes. Os casos de busca e teste são parametrizados, e os cenários são similares a tarefas já presentes nos dados anteriores; não se deve alegar generalização para famílias semânticas inéditas. O experimento de roster altera ordem, não nomes ou capacidades, e não é um teste OOD de novos papéis.

Há 15 linhas com exigências incompatíveis sobre um mesmo resultado final e `clarify` justificado; 15 linhas têm uma correção explícita posterior, que resolve o conflito e fundamenta `dispatch`. As demais são 30 buscas e 30 pedidos de teste, ambos `dispatch`. Cada item inclui origem sintética, identificação da família, variante, tipos de estresse, justificativa do rótulo e, para conflitos bloqueantes, uma pergunta de revisão ilustrativa. Os rótulos são julgamento de projeto, sem validação independente humana. Em especial, a tarefa de teste pode depender de inspecionar o código existente; o contrato permite essa inspeção ao despachar.

## Verificação CPU

Na raiz do projeto:

```bash
python scripts/build_stress_l4.py --verify
PYTHONPATH=. python tests/test_stress_l4.py
```

Para reconstruir determinísticamente o arquivo: `python scripts/build_stress_l4.py`. O gerador lê treino, validação e ambos os evals imutáveis, verificando identidade normalizada de mensagens do usuário e interseção dos IDs de família. Isso detecta duplicatas normalizadas e IDs iguais, não garante ausência de paráfrases, contaminação semântica ou independência de famílias. Os arquivos de referência, `src/rewards.py` e `results.tsv` não são alterados.

## Geração e pontuação

O `scripts/evaluate.py` escolhe um roster fixo pelo nome do split, substitui o prompt armazenado e não aceita este split; portanto não deve ser usado diretamente neste teste. Um gerador separado deve percorrer os itens em ordem, passar `row["messages"]` diretamente ao `tokenizer.apply_chat_template`, gerar em `model.eval()` e gravar JSONL com exatamente `{"id": row["id"], "raw_text": texto}` por item. Conservar as mesmas configurações de sampling, limite de tokens, semente por item e cache entre os sistemas comparados; no ambiente atualmente diagnosticado, use `use_cache=False`. Assim como no avaliador existente, se o prompt terminar em `<think>` e a saída decodificada não começar com esse marcador, restaure `<think>` no início de `raw_text`. Não se deve gerar exemplos few-shot com `build_system_prompt(..., few_shot=True)`: ele escolhe papéis por posição, o que fica semanticamente incorreto em rosters embaralhados. Se comparar prompting few-shot, construir exemplos independentes que nomeiem papéis por capacidade e mantenham paridade entre condições.

Pontue previsões já geradas sem carregar modelo ou escrever em `results.tsv`:

```bash
python scripts/score_stress_l4.py --predictions caminho/previsoes.jsonl --output caminho/pontuacoes.jsonl
```

O pontuador exige correspondência completa de IDs, rejeita duplicatas e discrepâncias entre o prompt e o roster de cada item e recusa sobrescrever o arquivo de saída. Ele passa explicitamente o roster de cada linha a `score_prediction`. A saída inclui scores por item e imprime hashes do conjunto e das previsões. Use artefatos separados para cada configuração e avalie métricas por categoria e família, sem tratar variantes como amostras independentes.

A pontuação determinística mantém as limitações já documentadas no README: palavras-chave em perguntas podem recompensar conteúdo irrelevante, a verificação de dependências não demonstra executabilidade e conjuntos de papéis esperados não são a única solução possível. Faça revisão semântica das perguntas, planos e preservação de restrições antes de concluir sobre qualidade. Os indícios de prompt sem cache não garantem qualidade ou estabilidade de uma nova execução completa.
