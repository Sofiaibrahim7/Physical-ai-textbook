import React from 'react';
import { AuthProvider } from './src/context/AuthContext';

export default function Root({ children }) {
  return (
    <AuthProvider>
      {children}
    </AuthProvider>
  );
}