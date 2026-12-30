import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { ThemeProvider } from 'styled-components';
import { describe, expect, it } from 'vitest';
import ProductCard from './product-card';

const render = (colors?: string[]) =>
  renderToStaticMarkup(
    React.createElement(
      ThemeProvider,
      { theme: { colors: {} } as never },
      React.createElement(
        MemoryRouter,
        null,
        React.createElement(ProductCard, {
          id: 1,
          name: 'Headset',
          category: 'headphones',
          price: 9,
          images: [],
          colors,
        }),
      ),
    ),
  );

describe('ProductCard', () => {
  it('shows one dot for each color', () => {
    const markup = render(['black', 'red']);
    expect(markup).toContain('aria-label="Available colors: black, red"');
    expect(markup).toContain('title="black"');
    expect(markup).toContain('title="red"');
    expect(markup).toContain('#FF0000');
  });

  it.each([[undefined], [[]]])('shows no dots without colors', (colors) => {
    expect(render(colors)).not.toContain('Available colors');
  });
});
