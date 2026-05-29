import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { HomePage } from '@/pages/home';
import { RealtimePage } from '@/pages/realtime-measure';
import { VideoCapturePage } from '@/pages/video-measure';
import { VideoResultPage } from '@/pages/video-result';

export function AppRouter() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/realtime" element={<RealtimePage />} />
        <Route path="/video" element={<VideoCapturePage />} />
        <Route path="/video/result" element={<VideoResultPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
