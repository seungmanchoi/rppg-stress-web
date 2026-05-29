import type { ButtonHTMLAttributes } from 'react';

export function Button(props: ButtonHTMLAttributes<HTMLButtonElement>) {
  const { style, ...rest } = props;
  return (
    <button
      {...rest}
      style={{
        padding: '10px 18px',
        borderRadius: 8,
        border: '1px solid #d1d5db',
        background: '#111827',
        color: 'white',
        cursor: 'pointer',
        ...style,
      }}
    />
  );
}
